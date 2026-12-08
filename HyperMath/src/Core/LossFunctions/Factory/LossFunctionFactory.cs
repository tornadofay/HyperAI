using Microsoft.Extensions.Logging;
using System.Numerics;

namespace HyperMath.src.Core.LossFunctions
{
    public enum LossFunctionType
    {
        MeanSquaredError,
        CrossEntropyLoss,
        BinaryCrossEntropyLoss,
        CategoricalCrossEntropyLoss,
        // Regression,

    }
}

namespace HyperMath.src.Core.LossFunctions.Factory
{
    public static class LossFunctionFactory<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public static ILossFunction<T> CreateLossFunction(LossFunctionType lossFunctionType, ILoggerFactory? loggerFactory = null, int axis = -1, float epsilon = 1e-7f,
            float posClassWeight = 1.0f,
            float negClassWeight = 1.0f,
            double labelSmoothing = 0)
        {
            return lossFunctionType switch
            {
                LossFunctionType.MeanSquaredError => new MeanSquaredError<T>(loggerFactory?.CreateLogger<MeanSquaredError<T>>()),
                LossFunctionType.CrossEntropyLoss => new CrossEntropyLoss<T>(axis, loggerFactory?.CreateLogger<CrossEntropyLoss<T>>()),
                LossFunctionType.BinaryCrossEntropyLoss => new BinaryCrossEntropyLoss<T>(loggerFactory?.CreateLogger<BinaryCrossEntropyLoss<T>>(),
                                                                                            epsilon,
                                                                                            posClassWeight,
                                                                                            negClassWeight),

                LossFunctionType.CategoricalCrossEntropyLoss => new CategoricalCrossEntropyLoss<T>(axis, labelSmoothing, loggerFactory?.CreateLogger<CategoricalCrossEntropyLoss<T>>()),
                // Add other loss functions
                _ => throw new NotSupportedException($"Loss function {lossFunctionType} is not supported.")
            };
        }
    }
}
