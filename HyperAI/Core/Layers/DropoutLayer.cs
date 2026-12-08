using HyperAI.Core.Data.Layers;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text;

namespace HyperAI.Core.Layers
{
    public class DropoutLayerParameters<T> : LayerParameters<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        /// <summary>
        /// The dropout rate represents the probability of dropping a unit.
        /// Must be between 0.0 (no dropout) and 1.0 (drop all units).
        /// </summary>
        public double DropoutRate { get; set; } = 0.5;

        public DropoutLayerParameters() : base(LayerType.Dropout) { }
    }

    public class DropoutLayer<T> : ILayer<T>, IDisposable
      where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private double _dropoutRate;
        private T _scale;
        private readonly ILogger _logger;
        private Tensor<T>? _mask;
        private bool _training; // Indicates whether the layer is in training mode
        private readonly int _parallelizationThreshold;
        private readonly object _lock = new();
        private bool _disposed;
        private readonly ThreadLocal<Random> _random;

        public string Name { get; private set; }
        public LayerType Type => LayerType.Dropout;
        public IEnumerable<Tensor<T>> GetParameters() => Enumerable.Empty<Tensor<T>>();
        public IEnumerable<Tensor<T>> GetGradients() => Enumerable.Empty<Tensor<T>>();
        public string ActivationFunctionName => "None";
        public int TotalParameters => 0;

        public DropoutLayer(
            double dropoutRate,
            string? name = null,
            ILogger<DropoutLayer<T>>? logger = null,
            int? seed = null)
        {
            if (dropoutRate < 0.0 || dropoutRate >= 1.0)
                throw new ArgumentOutOfRangeException(nameof(dropoutRate), "Dropout rate must be in the range [0.0, 1.0).");

            _dropoutRate = dropoutRate;
            _scale = T.CreateChecked(1.0 / (1.0 - dropoutRate));
            Name = name ?? $"DropoutLayer_{Guid.NewGuid():N}";
            _logger = logger ?? NullLogger<DropoutLayer<T>>.Instance;
            _parallelizationThreshold = Tensor<T>.ParallelizationThreshold;
            _random = new ThreadLocal<Random>(() => seed.HasValue ? new Random(seed.Value + Environment.CurrentManagedThreadId) : new Random(unchecked(Environment.TickCount * 31 + Environment.CurrentManagedThreadId)));
        }

        /// <summary>
        /// Sets the mode of the layer.
        /// </summary>
        /// <param name="training">True if the layer is in training mode; false for inference.</param>
        public void SetTraining(bool training)
        {
            _training = training;
            _logger.LogDebug("DropoutLayer '{Name}' set to {Mode} mode.", Name, training ? "training" : "inference");
        }

        public void Initialize()
        {
            // No initialization required for DropoutLayer as there are no trainable parameters.
            _logger.LogDebug("Initialized DropoutLayer '{Name}' with dropout rate {DropoutRate}.", Name, _dropoutRate);
        }

        public Tensor<T> Forward(Tensor<T> input)
        {
            ThrowIfDisposed();

            if (_training)
            {
                var mask = new Tensor<T>(input.Shape);
                var output = new Tensor<T>(input.Shape);
                var rand = _random.Value!;
                int total = mask.TotalSize;

                // Build mask and scaled output in one pass (avoids Multiply + MultiplyScalar temporaries).
                ReadOnlySpan<T> src = default;
                bool contiguous = false;
                try { src = input.AsReadOnlySpan(); contiguous = true; } catch (InvalidOperationException) { }

                Span<T> m = mask.AsSpan();
                Span<T> dst = output.AsSpan();
                if (contiguous)
                {
                    for (int i = 0; i < total; i++)
                    {
                        bool keep = rand.NextDouble() >= _dropoutRate;
                        m[i] = keep ? T.One : T.Zero;
                        dst[i] = keep ? src[i] * _scale : T.Zero;
                    }
                }
                else
                {
                    T[] srcArr = input.ToArray();
                    for (int i = 0; i < total; i++)
                    {
                        bool keep = rand.NextDouble() >= _dropoutRate;
                        m[i] = keep ? T.One : T.Zero;
                        dst[i] = keep ? srcArr[i] * _scale : T.Zero;
                    }
                }

                _mask = mask;
                _logger.LogDebug("Forward pass (training) completed for DropoutLayer '{Name}'.", Name);
                return output;
            }

            // Inference: identity (inverted dropout scales during training only).
            _logger.LogDebug("Forward pass (inference) completed for DropoutLayer '{Name}'.", Name);
            return input;
        }

        public Tensor<T> Backward(Tensor<T> outputGradient)
        {
            ThrowIfDisposed();

            if (_training)
            {
                if (_mask is null)
                    throw new InvalidOperationException("Mask has not been generated during forward pass.");

                var gradInput = new Tensor<T>(outputGradient.Shape);
                int total = gradInput.TotalSize;
                ReadOnlySpan<T> g = default;
                bool contiguous = false;
                try { g = outputGradient.AsReadOnlySpan(); contiguous = true; } catch (InvalidOperationException) { }

                ReadOnlySpan<T> m = _mask.AsSpan();
                Span<T> dst = gradInput.AsSpan();
                if (contiguous)
                {
                    for (int i = 0; i < total; i++)
                        dst[i] = m[i] == T.Zero ? T.Zero : g[i] * _scale;
                }
                else
                {
                    T[] gArr = outputGradient.ToArray();
                    for (int i = 0; i < total; i++)
                        dst[i] = m[i] == T.Zero ? T.Zero : gArr[i] * _scale;
                }

                _logger.LogDebug("Backward pass (training) started for DropoutLayer '{Name}'.", Name);
                return gradInput;
            }

            // Inference: identity gradient.
            _logger.LogDebug("Backward pass (inference) started for DropoutLayer '{Name}'.", Name);
            return outputGradient;
        }

        public void UpdateWeights(IOptimizer<T> optimizer)
        {
            // DropoutLayer has no weights to update
        }

        public void ClearGradients()
        {
            // DropoutLayer has no gradients to clear
        }

        public void Visualize()
        {
            _logger.LogInformation("Visualizing DropoutLayer '{Name}' with dropout rate {DropoutRate}.", Name, _dropoutRate);
        }

        public string GetSummary()
        {
            var sb = new StringBuilder();
            sb.AppendLine($"\tName: {Name}");
            sb.AppendLine($"\tType: Dropout Layer");
            sb.AppendLine($"\tDropout Rate: {_dropoutRate}");
            sb.AppendLine($"\tMode: {(_training ? "Training" : "Inference")}");
            sb.AppendLine($"\tParameters: {TotalParameters}");
            return sb.ToString();
        }

        public LayerData<T> GetLayerData()
        {
            return new DropoutLayerData<T>
            {
                LayerKind = "Dropout",
                Type = GetType().AssemblyQualifiedName,
                Name = Name,
                DropoutRate = _dropoutRate
            };
        }

        public void LoadLayerData(LayerData<T> data)
        {
            if (data is DropoutLayerData<T> dropoutData)
            {
                Name = dropoutData.Name;
                _dropoutRate = dropoutData.DropoutRate;
                _scale = T.CreateChecked(1.0 / (1.0 - _dropoutRate));
                _logger.LogInformation("DropoutLayer '{Name}' loaded successfully with dropout rate {DropoutRate}.", Name, _dropoutRate);
            }
            else
            {
                throw new InvalidOperationException($"Invalid layer data provided for DropoutLayer '{Name}'.");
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
                        _mask = null;
                        _random.Dispose();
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

        ~DropoutLayer()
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


    }

    /// <summary>
    /// Represents the serialized data for a DropoutLayer.
    /// </summary>
    public class DropoutLayerData<T> : LayerData<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>,
                   ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public double DropoutRate { get; set; }
    }
}
