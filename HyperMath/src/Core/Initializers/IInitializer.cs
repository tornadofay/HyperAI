using HyperMath.src.Core.Tensor;
using System.Numerics;

namespace HyperMath.src.Core.Initializers
{

    //private readonly ILogger _logger;

    //public HeInitializer(ILogger<HeInitializer<T>> logger = null)
    //{
    //    _logger = logger ?? NullLogger<HeInitializer<T>>.Instance;
    //}

    //if (_logger.IsEnabled(LogLevel.Debug))
    //{
    //    _logger.LogDebug("Initialize completed with Tensor Shape: [{tensor}], Offset: [{offset}], TotalSize: [{totalSize}]",
    //         tensor.GetShapeString(), tensor.Offset, tensor.TotalSize);
    //}
    //if (_logger.IsEnabled(LogLevel.Trace))
    //{
    //    _logger.LogTrace("Initialize Tensor Sample Values: [{tensor}]", tensor.GetSampleData());
    //}

    public interface IInitializer<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        /// <summary>
        /// Initializes the weights tensor according to the specific initialization scheme.
        /// </summary>
        /// <param name="weights">Weights tensor to initialize.</param>
        void Initialize(Tensor<T> weights);
    }
}
