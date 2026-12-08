using HyperMath.src.Core.LossFunctions;
using Microsoft.Extensions.Logging;
using System.Numerics;

namespace HyperMath.src.Core.Initializers
{
    public enum InitializerType
    {
        Xavier,
        He,
        RandomUniform,
        Normal,
        Zero
        // Add other initializers as needed
    }
}

namespace HyperMath.src.Core.Initializers.Factory
{
    public static class InitializerFactory<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public static IInitializer<T> Create(InitializerType initializerType, T min = default, T max = default, ILoggerFactory? loggerFactory = null)
        {
            return initializerType switch
            {
                InitializerType.Xavier => new XavierInitializer<T>(loggerFactory?.CreateLogger<XavierInitializer<T>>()),
                InitializerType.He => new HeInitializer<T>(loggerFactory?.CreateLogger<HeInitializer<T>>()),
                InitializerType.RandomUniform => new RandomUniformInitializer<T>(min, max, loggerFactory?.CreateLogger<RandomUniformInitializer<T>>()),
                InitializerType.Normal => new NormalInitializer<T>(T.Zero, T.Zero, loggerFactory?.CreateLogger<NormalInitializer<T>>()),
                InitializerType.Zero => new ZeroInitializer<T>(loggerFactory?.CreateLogger<ZeroInitializer<T>>()),
                _ => throw new NotSupportedException($"Initializer type {initializerType} is not supported.")
            };
        }
    }
}
