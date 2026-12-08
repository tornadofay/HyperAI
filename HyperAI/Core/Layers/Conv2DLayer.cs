using HyperAI.Core.Data.Layers;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperAI.Core.Layers
{
    public class Conv2DLayerData<T> : LayerData<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public int InChannels { get; set; }
        public int OutChannels { get; set; }
        public int KernelHeight { get; set; }
        public int KernelWidth { get; set; }
        public int Stride { get; set; } = 1;
        public int Padding { get; set; } = 0;
        public T[]? Weights { get; set; }
        public T[]? Biases { get; set; }
        public string? ActivationType { get; set; }
        public float ActivationAlpha { get; set; }
    }

    public class Conv2DLayer<T> : ILayer<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly ILogger _logger;
        private readonly object _lock = new();
        private readonly IInitializer<T> _weightInitializer;
        private readonly IInitializer<T> _biasInitializer;
        private readonly int _stride;
        private readonly int _padding;

        public Tensor<T> Weights { get; private set; } = null!; // [OutC, InC, Kh, Kw]
        public Tensor<T> Biases { get; private set; } = null!;  // [OutC]
        public Tensor<T> GradWeights { get; private set; } = null!;
        public Tensor<T> GradBiases { get; private set; } = null!;
        private Tensor<T>? _input;
        private Tensor<T>? _outputPre;

        public string Name { get; }
        public int InChannels { get; }
        public int OutChannels { get; }
        public int KernelHeight { get; }
        public int KernelWidth { get; }
        public int Stride => _stride;
        public int Padding => _padding;
        public int TotalParameters => (OutChannels * InChannels * KernelHeight * KernelWidth) + OutChannels;
        public IActivationFunction<T> Activation { get; }
        public string ActivationFunctionName => Activation.GetType().Name;

        public Conv2DLayer(int inChannels, int outChannels, int kernelHeight, int kernelWidth, int stride = 1, int padding = 0,
            IActivationFunction<T>? activation = null, IInitializer<T>? weightInitializer = null, IInitializer<T>? biasInitializer = null,
            string? name = null, ILogger<Conv2DLayer<T>>? logger = null)
        {
            if (inChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inChannels));
            if (outChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outChannels));
            if (kernelHeight <= 0) throw new ArgumentOutOfRangeException(nameof(kernelHeight));
            if (kernelWidth <= 0) throw new ArgumentOutOfRangeException(nameof(kernelWidth));
            if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
            if (padding < 0) throw new ArgumentOutOfRangeException(nameof(padding));
            InChannels = inChannels; OutChannels = outChannels; KernelHeight = kernelHeight; KernelWidth = kernelWidth;
            _stride = stride; _padding = padding;
            Activation = activation ?? new IdentityActivation<T>();
            _weightInitializer = weightInitializer ?? new HeInitializer<T>();
            _biasInitializer = biasInitializer ?? new ZeroInitializer<T>();
            Name = name ?? $"Conv2D_{inChannels}_{outChannels}_{kernelHeight}x{kernelWidth}";
            _logger = logger ?? NullLogger<Conv2DLayer<T>>.Instance;
            Weights = new Tensor<T>(new[] { OutChannels, InChannels, KernelHeight, KernelWidth });
            Biases = new Tensor<T>(new[] { OutChannels });
            GradWeights = new Tensor<T>(Weights.Shape);
            GradBiases = new Tensor<T>(Biases.Shape);
            ClearGradients();
        }

        public void Initialize() { _weightInitializer.Initialize(Weights); _biasInitializer.Initialize(Biases); }
        public void ClearGradients() { FillZero(GradWeights); FillZero(GradBiases); }

        public Tensor<T> Forward(Tensor<T> input)
        {
            if (input.Rank != 4) throw new ArgumentException($"Conv2D expects NCHW rank 4, got {input.Rank}.");
            if (input.Shape[1] != InChannels) throw new ArgumentException($"Conv2D input channels {input.Shape[1]} != {InChannels}.");
            lock (_lock)
            {
                _input = input;
                int n = input.Shape[0]; int h = input.Shape[2]; int w = input.Shape[3];
                int oh = (h + 2 * _padding - KernelHeight) / _stride + 1;
                int ow = (w + 2 * _padding - KernelWidth) / _stride + 1;
                if (oh <= 0 || ow <= 0) throw new ArgumentException("Conv2D output size invalid.");

                var pre = new Tensor<T>(new[] { n, OutChannels, oh, ow });
                var preSpan = pre.Memory.Span;
                var inSpan = input.Memory.Span;
                var wSpan = Weights.Memory.Span;
                var bSpan = Biases.Memory.Span;
                int inPlane = h * w;
                int inBatch = InChannels * inPlane;
                int outPlane = oh * ow;
                int outBatch = OutChannels * outPlane;
                int wOcStride = InChannels * KernelHeight * KernelWidth;
                int wIcStride = KernelHeight * KernelWidth;

                for (int b = 0; b < n; b++)
                {
                    int inB = b * inBatch;
                    int outB = b * outBatch;
                    for (int oc = 0; oc < OutChannels; oc++)
                    {
                        T bias = bSpan[oc];
                        int outOc = outB + oc * outPlane;
                        int wOc = oc * wOcStride;
                        for (int i = 0; i < oh; i++)
                        {
                            int ihBase = i * _stride - _padding;
                            int outRow = outOc + i * ow;
                            for (int j = 0; j < ow; j++)
                            {
                                int iwBase = j * _stride - _padding;
                                T sum = bias;
                                for (int ic = 0; ic < InChannels; ic++)
                                {
                                    int inIc = inB + ic * inPlane;
                                    int wIc = wOc + ic * wIcStride;
                                    for (int kh = 0; kh < KernelHeight; kh++)
                                    {
                                        int ih = ihBase + kh;
                                        if ((uint)ih >= (uint)h) continue;
                                        int inRow = inIc + ih * w;
                                        int wRow = wIc + kh * KernelWidth;
                                        for (int kw = 0; kw < KernelWidth; kw++)
                                        {
                                            int iw = iwBase + kw;
                                            if ((uint)iw >= (uint)w) continue;
                                            sum += inSpan[inRow + iw] * wSpan[wRow + kw];
                                        }
                                    }
                                }
                                preSpan[outRow + j] = sum;
                            }
                        }
                    }
                }

                _outputPre = pre;
                if (Activation is IdentityActivation<T>) return pre;
                var flat = pre.Reshape(new[] { n, OutChannels * oh * ow });
                var flatAct = Activation.Forward(flat);
                return flatAct.Reshape(pre.Shape);
            }
        }

        public Tensor<T> Backward(Tensor<T> outputGradient)
        {
            if (_input == null || _outputPre == null) throw new InvalidOperationException("Conv2D backward called before forward.");
            lock (_lock)
            {
                var input = _input;
                int n = input.Shape[0]; int h = input.Shape[2]; int w = input.Shape[3];
                int oh = _outputPre.Shape[2]; int ow = _outputPre.Shape[3];
                Tensor<T> gradPre;
                if (Activation is IdentityActivation<T>) gradPre = outputGradient;
                else
                {
                    var outAct = ForwardedActivationOutput(_outputPre);
                    var gradFlat = outputGradient.Reshape(new[] { n, OutChannels * oh * ow });
                    var outActFlat = outAct.Reshape(new[] { n, OutChannels * oh * ow });
                    gradPre = Activation.Backward(outActFlat, gradFlat).Reshape(_outputPre.Shape);
                }

                var gradInput = new Tensor<T>(input.Shape);
                var gSpan = gradPre.Memory.Span;
                var inSpan = input.Memory.Span;
                var giSpan = gradInput.Memory.Span;
                var wSpan = Weights.Memory.Span;
                var gwSpan = GradWeights.Memory.Span;
                var gbSpan = GradBiases.Memory.Span;
                int inPlane = h * w;
                int inBatch = InChannels * inPlane;
                int outPlane = oh * ow;
                int outBatch = OutChannels * outPlane;
                int wOcStride = InChannels * KernelHeight * KernelWidth;
                int wIcStride = KernelHeight * KernelWidth;

                for (int b = 0; b < n; b++)
                {
                    int inB = b * inBatch;
                    int outB = b * outBatch;
                    for (int oc = 0; oc < OutChannels; oc++)
                    {
                        int outOc = outB + oc * outPlane;
                        int wOc = oc * wOcStride;
                        T gb = gbSpan[oc];
                        for (int i = 0; i < oh; i++)
                        {
                            int ihBase = i * _stride - _padding;
                            int outRow = outOc + i * ow;
                            for (int j = 0; j < ow; j++)
                            {
                                T g = gSpan[outRow + j];
                                gb += g;
                                if (g == T.Zero) continue;
                                int iwBase = j * _stride - _padding;
                                for (int ic = 0; ic < InChannels; ic++)
                                {
                                    int inIc = inB + ic * inPlane;
                                    int wIc = wOc + ic * wIcStride;
                                    for (int kh = 0; kh < KernelHeight; kh++)
                                    {
                                        int ih = ihBase + kh;
                                        if ((uint)ih >= (uint)h) continue;
                                        int inIdxRow = inIc + ih * w;
                                        int wIdxRow = wIc + kh * KernelWidth;
                                        for (int kw = 0; kw < KernelWidth; kw++)
                                        {
                                            int iw = iwBase + kw;
                                            if ((uint)iw >= (uint)w) continue;
                                            int inIdx = inIdxRow + iw;
                                            int wIdx = wIdxRow + kw;
                                            gwSpan[wIdx] += inSpan[inIdx] * g;
                                            giSpan[inIdx] += wSpan[wIdx] * g;
                                        }
                                    }
                                }
                            }
                        }
                        gbSpan[oc] = gb;
                    }
                }
                return gradInput;
            }
        }

        private Tensor<T> ForwardedActivationOutput(Tensor<T> pre)
        {
            if (Activation is IdentityActivation<T>) return pre;
            int n = pre.Shape[0]; int oh = pre.Shape[2]; int ow = pre.Shape[3];
            var flat = pre.Reshape(new[] { n, OutChannels * oh * ow });
            return Activation.Forward(flat).Reshape(pre.Shape);
        }

        public void UpdateWeights(IOptimizer<T> optimizer)
        {
            var wFlat = Weights.Reshape(new[] { 1, Weights.TotalSize });
            var gFlat = GradWeights.Reshape(new[] { 1, GradWeights.TotalSize });
            optimizer.Update(wFlat, gFlat);
            CopyInto(Weights, wFlat.ToArray());
            var bFlat = Biases.Reshape(new[] { 1, Biases.TotalSize });
            var gbFlat = GradBiases.Reshape(new[] { 1, GradBiases.TotalSize });
            optimizer.Update(bFlat, gbFlat);
            CopyInto(Biases, bFlat.ToArray());
        }

        public void Visualize() { }
        public string GetSummary() => $"{Name}: Conv2D(in={InChannels}, out={OutChannels}, k={KernelHeight}x{KernelWidth}, s={_stride}, p={_padding}, act={ActivationFunctionName}, params={TotalParameters})";
        public IEnumerable<Tensor<T>> GetParameters() { yield return Weights; yield return Biases; }
        public IEnumerable<Tensor<T>> GetGradients() { yield return GradWeights; yield return GradBiases; }

        public LayerData<T> GetLayerData()
        {
            return new Conv2DLayerData<T>
            {
                LayerKind = "Conv2D", Type = typeof(Conv2DLayer<T>).Name, Name = Name,
                InChannels = InChannels, OutChannels = OutChannels, KernelHeight = KernelHeight, KernelWidth = KernelWidth,
                Stride = _stride, Padding = _padding,
                Weights = Weights.ToArray(), Biases = Biases.ToArray(),
                ActivationType = ActivationFunctionName.Replace("Activation`1", "").Replace("Activation", ""), ActivationAlpha = 0
            };
        }

        public void LoadLayerData(LayerData<T> data)
        {
            if (data is not Conv2DLayerData<T> d) throw new ArgumentException("Invalid Conv2D layer data.");
            if (d.Weights != null) CopyInto(Weights, d.Weights);
            if (d.Biases != null) CopyInto(Biases, d.Biases);
        }

        private static void FillZero(Tensor<T> t)
        {
            var s = t.Memory.Span;
            s.Clear();
        }

        private static void CopyInto(Tensor<T> t, T[] values)
        {
            if (values.Length != t.TotalSize) throw new ArgumentException("Size mismatch loading tensor.");
            values.AsSpan().CopyTo(t.Memory.Span);
        }
    }
}
