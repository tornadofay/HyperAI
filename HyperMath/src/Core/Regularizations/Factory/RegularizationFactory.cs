using HyperMath.src.Core.Initializers;
using Microsoft.Extensions.Logging;
using System.Numerics;

namespace HyperMath.src.Core.Regularizations
{
    public enum RegularizationType
    {
        None,
        L1,
        L2,
        // Add other regularization types as needed
    }
}
namespace HyperMath.src.Core.Regularizations.Factory
{
    public static class RegularizationFactory<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public static IRegularization<T>? CreateRegularization(RegularizationType regularizationType, T lambda, ILoggerFactory? loggerFactory = null)
        {
            return regularizationType switch
            {
                RegularizationType.None => null,
                RegularizationType.L1 => new L1Regularization<T>(lambda, loggerFactory?.CreateLogger<L1Regularization<T>>()),
                RegularizationType.L2 => new L2Regularization<T>(lambda, loggerFactory?.CreateLogger<L2Regularization<T>>()),
                // Add other regularization methods
                _ => throw new NotSupportedException($"Regularization type {regularizationType} is not supported.")
            };
        }
    }
}
