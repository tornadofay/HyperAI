using HyperMath.src.Core.Tensor;
using System.Numerics;

namespace HyperMath.src.Core.LossFunctions
{
    public interface ILossFunction<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        /// <summary>Computes loss. When fromLogits is true, predictions are treated as logits.</summary>
        T ComputeLoss(Tensor<T> predicted, Tensor<T> target, bool fromLogits = true);

        /// <summary>Computes gradient w.r.t. predictions. Must use the same fromLogits mode as ComputeLoss.</summary>
        Tensor<T> ComputeGradient(Tensor<T> predicted, Tensor<T> target, bool fromLogits = true);
    }
}
