using Microsoft.Extensions.Logging;
using System.Numerics;

namespace HyperMath.src.Core.Optimizers
{
    public enum OptimizerType
    {
        SGD,
        Adam,
      //  RMSprop,
      //  AdaGrad
    }
}

    namespace HyperMath.src.Core.Optimizers.Factory
{
    public static class OptimizerFactory<T> 
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public static IOptimizer<T> CreateOptimizer(OptimizerType optimizerType, T learningRate, T beta1, T beta2, ILoggerFactory? loggerFactory = null)
        {
            return optimizerType switch
            {
                OptimizerType.SGD => new SGDOptimizer<T>(learningRate, loggerFactory?.CreateLogger<SGDOptimizer<T>>()),
                OptimizerType.Adam => new AdamOptimizer<T>(learningRate, beta1, beta2, loggerFactory?.CreateLogger<AdamOptimizer<T>>()),
                // Add other optimizers
                _ => throw new NotSupportedException($"Optimizer type {optimizerType} is not supported.")
            };
        }
    }
}
