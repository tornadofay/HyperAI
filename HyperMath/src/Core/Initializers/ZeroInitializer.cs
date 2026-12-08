using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.Initializers
{
    public class ZeroInitializer<T> : IInitializer<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {

        private readonly ILogger _logger;

        public ZeroInitializer(ILogger<ZeroInitializer<T>>? logger = null)
        {
            _logger = logger ?? NullLogger<ZeroInitializer<T>>.Instance;
        }

        

        public void Initialize(Tensor<T> tensor)
        {
            tensor.Fill(T.Zero);

            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Initialize completed with Tensor Shape: [{tensor}], Offset: [{offset}], TotalSize: [{totalSize}]",
                     tensor.GetShapeString(), tensor.Offset, tensor.TotalSize);
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Initialize Tensor Sample Values: [{tensor}]", tensor.GetSampleData());
            }
        }
    }
}
