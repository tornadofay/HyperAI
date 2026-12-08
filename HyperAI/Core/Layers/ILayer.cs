using HyperAI.Core.Data.Layers;
using HyperAI.Loggings;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using System.Numerics;

namespace HyperAI.Core.Layers
{
    public interface ILayer<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {

        // Properties
        string Name { get; }
        int TotalParameters { get; }
        string ActivationFunctionName { get; }

        // Methods
        void Initialize();
        Tensor<T> Forward(Tensor<T> input);
        Tensor<T> Backward(Tensor<T> outputGradient);
        void UpdateWeights(IOptimizer<T> optimizer);
        void ClearGradients();
       // void LogDetails();
        void Visualize();
        IEnumerable<Tensor<T>> GetParameters();
        IEnumerable<Tensor<T>> GetGradients();

        LayerData<T> GetLayerData();
        void LoadLayerData(LayerData<T> data);

        string GetSummary();
    }
}
