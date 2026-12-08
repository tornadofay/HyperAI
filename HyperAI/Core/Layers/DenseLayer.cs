using HyperAI.Core.Data.Layers;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.ActivationFunctions.Factory;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text;

namespace HyperAI.Core.Layers
{
    public class DenseLayerParameters<T> : LayerParameters<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public int InputSize { get; set; }
        public int OutputSize { get; set; }

        public DenseLayerParameters() : base(LayerType.Dense)
        {
        }
    }

    public class DenseLayer<T> : ILayer<T>, IDisposable
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        // Properties with private setters for immutability
        public Tensor<T> Weights { get; private set; }
        public Tensor<T> Biases { get; private set; }
        public Tensor<T> Input { get; private set; }
        public Tensor<T> Output { get; private set; }
        public Tensor<T> Gradients { get; private set; }
        public Tensor<T> GradBiases { get; private set; }
        public IInitializer<T> WeightInitializer { get; }
        public IInitializer<T> BiasInitializer { get; }
        public IActivationFunction<T> Activation { get; private set; }
        public string Name { get; private set; }
        public int NumInputs { get; private set; }
        public int NumOutputs { get; private set; }
        public int TotalParameters { get; private set; }
        public string ActivationFunctionName => Activation.GetType().Name;

        private readonly ILogger _logger;
        private readonly int _parallelizationThreshold;
        private readonly object _lock = new();
        private TensorArena<T> _parameterArena = new();
        private bool _disposed;

        public DenseLayer(
            int inputSize,
            int outputSize,
            IActivationFunction<T> activation,
            IInitializer<T>? weightInitializer = null,
            IInitializer<T>? biasInitializer = null,
            string? name = null,
            ILogger<DenseLayer<T>>? logger = null)
        {
            if (inputSize <= 0) throw new ArgumentOutOfRangeException(nameof(inputSize), "Input size must be positive.");
            if (outputSize <= 0) throw new ArgumentOutOfRangeException(nameof(outputSize), "Output size must be positive.");

            NumInputs = inputSize;
            NumOutputs = outputSize;
            Activation = activation ?? throw new ArgumentNullException(nameof(activation));
            WeightInitializer = weightInitializer ?? new XavierInitializer<T>();
            BiasInitializer = biasInitializer ?? new ZeroInitializer<T>();
            Name = name ?? $"DenseLayer_{Guid.NewGuid():N}";
            _logger = logger ?? NullLogger<DenseLayer<T>>.Instance;
            _parallelizationThreshold = Tensor<T>.ParallelizationThreshold;

            InitializeTensors();
            TotalParameters = (inputSize * outputSize) + outputSize;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void InitializeTensors()
        {
            using (_parameterArena.BeginScope())
            {
                Weights = new Tensor<T>(NumInputs, NumOutputs);
                Biases = new Tensor<T>(1, NumOutputs);
                Gradients = new Tensor<T>(Weights.Shape);
                GradBiases = new Tensor<T>(Biases.Shape);
            }

            ClearGradients();
        }


        public void Initialize()
        {
            ThrowIfDisposed();

            try
            {
                WeightInitializer.Initialize(Weights);
                BiasInitializer.Initialize(Biases);
                _logger.LogDebug("Initialized DenseLayer '{Name}' with {TotalParameters} parameters", Name, TotalParameters);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to initialize layer '{Name}'", Name);
                throw;
            }
        }

        public Tensor<T> Forward(Tensor<T> input)
        {
            ThrowIfDisposed();

            if (input.Shape[1] != NumInputs)
            {
                throw new ArgumentException(
                    $"Input tensor columns ({input.Shape[1]}) do not match expected input size ({NumInputs}).",
                    nameof(input));
            }

            lock (_lock)
            {
                try
                {
                    Input = input;

                    var preActivation = input.MatMul(Weights).Add(Biases);
                    Output = Activation.Forward(preActivation);

                    return Output;
                }
                catch (Exception ex)
                {
                    _logger.LogError(ex, "Forward pass failed for layer '{Name}'", Name);
                    throw;
                }
            }
        }

        public Tensor<T> Backward(Tensor<T> outputGradient)
        {
            ThrowIfDisposed();

            if (outputGradient.Shape[1] != NumOutputs)
            {
                throw new ArgumentException("Output gradient shape does not match the number of outputs.");
            }

            lock (_lock)
            {
                try
                {
                    var gradPreActivation = Activation.Backward(Output, outputGradient);

                    return ShouldParallelize()
                        ? ParallelBackward(gradPreActivation)
                        : SerialBackward(gradPreActivation);
                }
                catch (Exception ex)
                {
                    _logger.LogError(ex, "Backward pass failed for layer '{Name}'", Name);
                    throw;
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private bool ShouldParallelize() =>
          NumInputs * NumOutputs > _parallelizationThreshold;

        private Tensor<T> ParallelBackward(Tensor<T> gradPreActivation)
        {
            var inputTranspose = Input.Transpose(0, 1);
            var weightsTranspose = Weights.Transpose(0, 1);

            Parallel.Invoke(
                () => UpdateWeightGradients(inputTranspose, gradPreActivation),
                () => UpdateBiasGradients(gradPreActivation)
            );

            return gradPreActivation.MatMul(weightsTranspose);
        }

        private Tensor<T> SerialBackward(Tensor<T> gradPreActivation)
        {
            var inputTranspose = Input.Transpose(0, 1);
            var weightsTranspose = Weights.Transpose(0, 1);

            var gradWeights = inputTranspose.MatMul(gradPreActivation);
            Gradients.AddInPlace(gradWeights);

            var gradBiases = gradPreActivation.Sum(axis: 0).ExpandDims(0);
            GradBiases.AddInPlace(gradBiases);

            return gradPreActivation.MatMul(weightsTranspose);
        }



        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void UpdateWeightGradients(Tensor<T> inputTranspose, Tensor<T> gradPreActivation)
        {
            var gradWeights = inputTranspose.MatMul(gradPreActivation);
            Gradients.AddInPlace(gradWeights);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void UpdateBiasGradients(Tensor<T> gradPreActivation)
        {
            var gradBiases = gradPreActivation.Sum(axis: 0).ExpandDims(0);
            GradBiases.AddInPlace(gradBiases);
        }

        public void UpdateWeights(IOptimizer<T> optimizer)
        {
            ThrowIfDisposed();
            ArgumentNullException.ThrowIfNull(optimizer);

            lock (_lock)
            {
                optimizer.Update(Weights, Gradients);
                optimizer.Update(Biases, GradBiases);
                _logger.LogDebug("Weights updated for layer '{Name}'", Name);
            }
        }

        public void ClearGradients()
        {
            ThrowIfDisposed();

            lock (_lock)
            {
                Gradients.Fill(T.Zero);
                GradBiases.Fill(T.Zero);
                _logger.LogDebug("Gradients cleared for layer '{Name}'", Name);
            }
        }

        protected virtual void Dispose(bool disposing)
        {
            if (!_disposed)
            {
                if (disposing)
                {
                    lock (_lock)
                    {
                        _parameterArena.Dispose();

                        Weights = null!;
                        Biases = null!;
                        Gradients = null!;
                        GradBiases = null!;
                        Input = null!;
                        Output = null!;
                    }
                }
                _disposed = true;
            }
        }

        public void Dispose()
        {
            Dispose(disposing: true);
            GC.SuppressFinalize(this);
        }

        ~DenseLayer()
        {
            Dispose(disposing: false);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void ThrowIfDisposed()
        {
            if (_disposed)
            {
                throw new ObjectDisposedException(Name);
            }
        }

        public void Visualize()
        {
            // Implement visualization logic
            _logger.LogInformation("Visualizing layer '{Name}'.", Name);
        }

        public IEnumerable<Tensor<T>> GetParameters()
        {
            yield return Weights;
            yield return Biases;
        }

        public IEnumerable<Tensor<T>> GetGradients()
        {
            yield return Gradients;
            yield return GradBiases;
        }


        public string GetSummary()
        {
            var sb = new StringBuilder();
            sb.AppendLine($"\tName: {Name}");
            sb.AppendLine($"\tType: Dense Layer");
            sb.AppendLine($"\tInput Shape: [{NumInputs}]");
            sb.AppendLine($"\tOutput Shape: [{NumOutputs}]");
            sb.AppendLine($"\tActivation: {Activation.GetType().Name}");
            sb.AppendLine($"\tParameters: {TotalParameters}");
            return sb.ToString();
        }

        public LayerData<T> GetLayerData()
        {
            return new DenseLayerData<T>
            {
                LayerKind = "Dense",
                Type = GetType().AssemblyQualifiedName,
                Name = Name,
                NumInputs = NumInputs,
                NumOutputs = NumOutputs,
                Weights = Weights.ToArray(),
                Biases = Biases.ToArray(),
                WeightShape = Weights.Shape,
                BiasShape = Biases.Shape,
                ActivationFunctionType = GetActivationFunctionType(Activation),
                ActivationAlpha = default
            };
        }

        private static ActivationFunctionType GetActivationFunctionType(IActivationFunction<T> activation)
        {
            return activation switch
            {
                SigmoidActivation<T> => ActivationFunctionType.Sigmoid,
                ReLUActivation<T> => ActivationFunctionType.Relu,
                TanhActivation<T> => ActivationFunctionType.Tanh,
                SoftmaxActivation<T> => ActivationFunctionType.Softmax,
                LeakyReLUActivation<T> => ActivationFunctionType.LeakyReLU,
                IdentityActivation<T> => ActivationFunctionType.Identity,
                ArcTanActivation<T> => ActivationFunctionType.ArcTan,
                PReLUActivation<T> => ActivationFunctionType.PReLU,
                ELUActivation<T> => ActivationFunctionType.ELU,
                SELUActivation<T> => ActivationFunctionType.SELU,
                SwishActivation<T> => ActivationFunctionType.Swish,
                GELUActivation<T> => ActivationFunctionType.GELU,
                MaxoutActivation<T> => ActivationFunctionType.Maxout,
                BinaryStepActivation<T> => ActivationFunctionType.BinaryStep,
                SoftplusActivation<T> => ActivationFunctionType.Softplus,
                MishActivation<T> => ActivationFunctionType.Mish,
                HardSigmoidActivation<T> => ActivationFunctionType.HardSigmoid,
                HardTanhActivation<T> => ActivationFunctionType.HardTanh,
                _ => ActivationFunctionType.None
            };
        }

        public void LoadLayerData(LayerData<T> data)
        {
            if (data is not DenseLayerData<T> denseData)
                throw new InvalidOperationException($"Invalid layer data provided for layer '{Name}'.");

            Name = denseData.Name;
            NumInputs = denseData.NumInputs;
            NumOutputs = denseData.NumOutputs;

            var newArena = new TensorArena<T>();
            Tensor<T> weights;
            Tensor<T> biases;
            Tensor<T> gradients;
            Tensor<T> gradBiases;

            using (newArena.BeginScope())
            {
                weights = new Tensor<T>(true, denseData.Weights, denseData.WeightShape);
                biases = new Tensor<T>(true, denseData.Biases, denseData.BiasShape);
                gradients = new Tensor<T>(weights.Shape);
                gradients.Fill(T.Zero);
                gradBiases = new Tensor<T>(biases.Shape);
                gradBiases.Fill(T.Zero);
            }

            var activation = ActivationFunctionFactory<T>.Create(denseData.ActivationFunctionType, alpha: denseData.ActivationAlpha)
                ?? throw new InvalidOperationException($"Could not create activation '{denseData.ActivationFunctionType}' for layer '{Name}'.");

            _parameterArena.Dispose();
            _parameterArena = newArena;

            Weights = weights;
            Biases = biases;
            Gradients = gradients;
            GradBiases = gradBiases;
            Activation = activation;
            TotalParameters = (NumInputs * NumOutputs) + NumOutputs;

            _logger.LogInformation("Layer '{Name}' loaded successfully.", Name);
        }
    }

}
