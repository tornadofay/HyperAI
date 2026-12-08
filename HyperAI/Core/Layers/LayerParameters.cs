using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using System.Numerics;

namespace HyperAI.Core.Layers
{
    public abstract class LayerParameters<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public LayerType LayerType { get; }
        public ActivationFunctionType ActivationFunction { get; set; }
        public T ActivationAlpha { get; set; } = default; // For activation functions that require alpha
        public InitializerType WeightInitializer { get; set; }
        public T WeightInitializerMin { get; set; } = default;
        public T WeightInitializerMax { get; set; } = default;
        public InitializerType BiasInitializer { get; set; }
        public T BiasInitializerMin { get; set; } = default;
        public T BiasInitializerMax { get; set; } = default;
        public string Name { get; set; }

        protected LayerParameters(LayerType layerType)
        {
            LayerType = layerType;
        }
    }
}
