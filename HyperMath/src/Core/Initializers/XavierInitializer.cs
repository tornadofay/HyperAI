using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.Initializers
{
    public class XavierInitializer<T> : IInitializer<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly ThreadLocal<Random> _threadLocalRng = new(() => new Random(Guid.NewGuid().GetHashCode()));


        private readonly ILogger _logger;

        public XavierInitializer(ILogger<XavierInitializer<T>>? logger = null)
        {
            _logger = logger ?? NullLogger<XavierInitializer<T>>.Instance;
        }

        

        public void Initialize(Tensor<T> tensor)
        {
            if (tensor.Rank == 0)
                return;

            int fanIn = tensor.ShapeUnsafeRef[0];
            int fanOut = tensor.Rank > 1 ? tensor.ShapeUnsafeRef[^1] : tensor.ShapeUnsafeRef[0];
            if (fanIn <= 0) fanIn = 1;
            if (fanOut <= 0) fanOut = 1;

            // Glorot/Xavier uniform: U(-limit, limit), limit = sqrt(6 / (fanIn + fanOut))
            double limit = Math.Sqrt(6.0 / (fanIn + fanOut));
            tensor.ScalarInPlaceOperation(_ =>
            {
                double val = (_threadLocalRng.Value!.NextDouble() * 2.0 - 1.0) * limit;
                return T.CreateChecked(val);
            }, OperationType.Other);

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
