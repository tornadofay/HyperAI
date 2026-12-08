using HyperAI.Core.Data.NeuralNetworks;
using HyperAI.Core.Data.Layers;
using HyperAI.Core.Layers;
using HyperAI.Visualizations;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Collections.Concurrent;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Xml.Linq;

namespace HyperAI.Core.NeuralNetworks
{

    public class NeuralNetwork<T> : IDisposable, IAsyncDisposable
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly object _syncLock = new object();
        private readonly List<ILayer<T>> _layers;
        private readonly ILogger _logger;
        private readonly IVisualizer<T> _visualizer;
        private Tensor<T>? _input;
        private Tensor<T>? _output;
        private bool _isDisposed;
        private bool _isTraining = true;

        // Thread-safe properties
        private int _totalParameters;
        public int TotalParameters => _totalParameters;
        public IReadOnlyList<ILayer<T>> Layers
        {
            get { lock (_syncLock) return _layers.ToArray(); }
        }
        public int InputSize { get { lock (_syncLock) return _layers.OfType<DenseLayer<T>>().FirstOrDefault()?.NumInputs ?? 0; } }
        public int OutputSize { get { lock (_syncLock) return _layers.OfType<DenseLayer<T>>().LastOrDefault()?.NumOutputs ?? 0; } }
        public Tensor<T>? Input => _input;
        public Tensor<T>? Output => _output;

        public NeuralNetwork(IVisualizer<T> visualizer, ILogger<NeuralNetwork<T>>? logger = null)
        {
            _layers = new List<ILayer<T>>();
            _logger = logger ?? NullLogger<NeuralNetwork<T>>.Instance;
            _visualizer = visualizer ?? throw new ArgumentNullException(nameof(visualizer));
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public ValueTask<Tensor<T>> ForwardAsync(Tensor<T> input, CancellationToken cancellationToken = default, TensorArena<T>? arena = null)
        {
            ThrowIfDisposed();

            // When an arena is supplied, all dimension-based allocations made by
            // the layers during this forward pass use arena storage.
            using IDisposable? arenaScope = arena?.BeginScope();

            _input = input;
            Tensor<T> output = input;

            try
            {
                foreach (var layer in _layers)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    output = layer.Forward(output);
                }

                _output = output;
                return ValueTask.FromResult(output);
            }
            catch
            {
                _output = null;
                throw;
            }
        }

        public NeuralNetwork<T> AddLayer(ILayer<T> layer)
        {
            ThrowIfDisposed();
            ArgumentNullException.ThrowIfNull(layer);

            lock (_syncLock)
            {
                _layers.Add(layer);
                Interlocked.Add(ref _totalParameters, layer.TotalParameters);

                //if (!_layers.Skip(1).Any()) // First layer
                // {
                //     InputSize = layer.NumInputs;
                //   }
                //  OutputSize = layer.NumOutputs;

                _logger.LogInformation("Added layer: {LayerName}. Total parameters: {TotalParams}",
                    layer.Name, _totalParameters);
            }

            return this;
        }

        public bool IsTraining => _isTraining;

        public void SetTraining(bool training)
        {
            lock (_syncLock)
            {
                _isTraining = training;
                foreach (var layer in _layers)
                {
                    if (layer is DropoutLayer<T> dlayer)
                        dlayer.SetTraining(training);

                    if (layer is StandardBatchNormalizationLayer<T> sstb)
                        sstb.IsTraining = training;
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public Task InitializeWeightsAsync(CancellationToken cancellationToken = default)
        {
            ThrowIfDisposed();

            foreach (var layer in _layers)
            {
                cancellationToken.ThrowIfCancellationRequested();
                layer.Initialize();
            }

            RecomputeTotalParameters();
            _logger.LogInformation("Network Initialized With Total Parameters: {TotalParams}", _totalParameters);
            return Task.CompletedTask;
        }

        private void RecomputeTotalParameters()
        {
            lock (_syncLock)
            {
                _totalParameters = _layers.Sum(l => l.TotalParameters);
            }
        }

        /// <summary>Synchronous convenience wrapper around <see cref="ForwardAsync"/>.</summary>
        public Tensor<T> Forward(Tensor<T> input, TensorArena<T>? arena = null)
        {
            return ForwardAsync(input, arena: arena).GetAwaiter().GetResult();
        }

        /// <summary>Synchronous convenience wrapper around <see cref="InitializeWeightsAsync"/>.</summary>
        public void InitializeWeights()
        {
            InitializeWeightsAsync().GetAwaiter().GetResult();
        }

        public async Task SaveAsync(string filePath, CancellationToken cancellationToken = default)
        {
            ThrowIfDisposed();

            // Serialize concrete layer data types (not the abstract LayerData<T> declaration).
            var payload = new
            {
                FormatVersion = 1,
                CreatedUtc = DateTime.UtcNow,
                LayerCount = _layers.Count,
                LayersData = _layers.Select(layer => (object)layer.GetLayerData()).ToList(),
                LossFunctionType = (string?)null,
                OptimizerType = (string?)null
            };

            var options = new JsonSerializerOptions
            {
                WriteIndented = true
            };

            using var stream = File.Create(filePath);
            await JsonSerializer.SerializeAsync(stream, payload, options, cancellationToken);

            _logger.LogInformation("Neural network saved to {FilePath}", filePath);
        }

        public async Task LoadAsync(string filePath, CancellationToken cancellationToken = default)
        {
            ThrowIfDisposed();

            using var stream = File.OpenRead(filePath);
            using var doc = await JsonDocument.ParseAsync(stream, cancellationToken: cancellationToken);
            var root = doc.RootElement;

            if (root.TryGetProperty("FormatVersion", out var versionEl) && versionEl.ValueKind == JsonValueKind.Number)
            {
                int version = versionEl.GetInt32();
                if (version != 1)
                    throw new InvalidOperationException($"Unsupported checkpoint format version {version} (expected 1).");
            }

            if (!root.TryGetProperty("LayersData", out var layersElement) || layersElement.ValueKind != JsonValueKind.Array)
                throw new InvalidOperationException("Invalid checkpoint: missing LayersData.");

            var layerElements = layersElement.EnumerateArray().ToList();
            if (root.TryGetProperty("LayerCount", out var countEl) && countEl.ValueKind == JsonValueKind.Number && countEl.GetInt32() != layerElements.Count)
                throw new InvalidOperationException("Invalid checkpoint: LayerCount does not match LayersData length.");

            if (layerElements.Count != _layers.Count)
                throw new InvalidOperationException($"Checkpoint layer count ({layerElements.Count}) does not match network ({_layers.Count}).");

            for (int i = 0; i < _layers.Count; i++)
            {
                var el = layerElements[i];
                var typeName = el.TryGetProperty("Type", out var t) ? t.GetString() : null;
                string? layerKind = el.TryGetProperty("LayerKind", out var k) ? k.GetString() : null;

                string? kind = layerKind ?? typeName;
                LayerData<T>? data = null;
                if (kind == "Dense" || (kind != null && kind.Contains("DenseLayerData")))
                    data = el.Deserialize<DenseLayerData<T>>();
                else if (kind == "BatchNormalization" || kind == "StandardBatchNormalization" || (kind != null && kind.Contains("BatchNormalizationLayerData")))
                    data = el.Deserialize<BatchNormalizationLayerData<T>>();
                else if (kind == "Dropout" || (kind != null && kind.Contains("DropoutLayerData")))
                    data = el.Deserialize<DropoutLayerData<T>>();
                else if (kind == "Conv2D" || (kind != null && kind.Contains("Conv2DLayerData")))
                    data = el.Deserialize<Conv2DLayerData<T>>();
                else if (kind == "Flatten" || (kind != null && kind.Contains("FlattenLayerData")))
                    data = el.Deserialize<FlattenLayerData<T>>();

                // Fallback by layer instance type
                data ??= _layers[i] switch
                {
                    DenseLayer<T> => el.Deserialize<DenseLayerData<T>>(),
                    StandardBatchNormalizationLayer<T> => el.Deserialize<BatchNormalizationLayerData<T>>(),
                    DropoutLayer<T> => el.Deserialize<DropoutLayerData<T>>(),
                    Conv2DLayer<T> => el.Deserialize<Conv2DLayerData<T>>(),
                    FlattenLayer<T> => el.Deserialize<FlattenLayerData<T>>(),
                    _ => throw new InvalidOperationException($"Unsupported layer type for checkpoint load: {_layers[i].GetType().Name}")
                };

                if (data == null)
                    throw new InvalidOperationException($"Failed to deserialize layer data at index {i}.");
                _layers[i].LoadLayerData(data);
            }

            RecomputeTotalParameters();
            _logger.LogInformation("Neural network loaded from {FilePath}", filePath);
        }

        private void ThrowIfDisposed()
        {
            if (_isDisposed)
            {
                throw new ObjectDisposedException(nameof(NeuralNetwork<T>));
            }
        }

        public async ValueTask DisposeAsync()
        {
            if (_isDisposed)
                return;

            await DisposeAsyncCore().ConfigureAwait(false);

            Dispose(disposing: false);
            GC.SuppressFinalize(this);
        }

        protected virtual async ValueTask DisposeAsyncCore()
        {
            foreach (var layer in _layers)
            {
                if (layer is IAsyncDisposable asyncDisposable)
                {
                    await asyncDisposable.DisposeAsync().ConfigureAwait(false);
                }
                else if (layer is IDisposable disposable)
                {
                    disposable.Dispose();
                }
            }

            _input = null;
            _output = null;
            _layers.Clear();
        }

        public void Dispose()
        {
            if (_isDisposed)
                return;

            Dispose(true);
            GC.SuppressFinalize(this);
        }

        protected virtual void Dispose(bool disposing)
        {
            if (_isDisposed)
                return;

            if (disposing)
            {
                foreach (var layer in _layers)
                {
                    if (layer is IDisposable disposable)
                    {
                        disposable.Dispose();
                    }
                }

                _input = null;
                _output = null;
                _layers.Clear();
            }

            _isDisposed = true;
        }

        public string GetNetworkSummary()
        {
            StringBuilder sb = new StringBuilder();
            sb.AppendLine("Neural Network Structure:");
            sb.AppendLine(new string('=', 30));

            int layerIndex = 1;
            foreach (var layer in Layers)
            {
                sb.AppendLine($"Layer {layerIndex}:");
                sb.AppendLine(layer.GetSummary());
                sb.AppendLine(new string('-', 30));
                layerIndex++;
            }

            sb.AppendLine($"Total Parameters: {TotalParameters}");
            return sb.ToString();
        }
    }
}
