using HyperAI.Core.Data.Layers;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperAI.Core.Layers
{
    public class FlattenLayerData<T> : LayerData<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public int[]? InputShape { get; set; }
    }

    public class FlattenLayer<T> : ILayer<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly ILogger _logger;
        private int[]? _inputShape;

        public string Name { get; }
        public int TotalParameters => 0;
        public string ActivationFunctionName => "None";

        public FlattenLayer(string? name = null, ILogger<FlattenLayer<T>>? logger = null)
        {
            Name = name ?? "Flatten";
            _logger = logger ?? NullLogger<FlattenLayer<T>>.Instance;
        }

        public void Initialize() { }
        public void ClearGradients() { }
        public void UpdateWeights(IOptimizer<T> optimizer) { }
        public void Visualize() { }
        public IEnumerable<Tensor<T>> GetParameters() => Array.Empty<Tensor<T>>();
        public IEnumerable<Tensor<T>> GetGradients() => Array.Empty<Tensor<T>>();
        public string GetSummary() => $"{Name}: Flatten";

        public Tensor<T> Forward(Tensor<T> input)
        {
            _inputShape = input.Shape.ToArray();
            if (_inputShape.Length == 2) return input;
            int batch = _inputShape[0];
            int features = 1;
            for (int i = 1; i < _inputShape.Length; i++) features *= _inputShape[i];
            return input.Reshape(new[] { batch, features });
        }

        public Tensor<T> Backward(Tensor<T> outputGradient)
        {
            if (_inputShape == null) throw new InvalidOperationException("Flatten backward called before forward.");
            return outputGradient.Reshape(_inputShape);
        }

        public LayerData<T> GetLayerData() => new FlattenLayerData<T>
        {
            LayerKind = "Flatten",
            Type = typeof(FlattenLayer<T>).Name,
            Name = Name,
            InputShape = _inputShape?.ToArray()
        };

        public void LoadLayerData(LayerData<T> data)
        {
            if (data is FlattenLayerData<T> d)
                _inputShape = d.InputShape?.ToArray();
        }
    }
}
