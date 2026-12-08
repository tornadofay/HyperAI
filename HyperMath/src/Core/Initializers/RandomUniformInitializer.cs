using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.Initializers
{
    public class RandomUniformInitializer<T> : IInitializer<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly ThreadLocal<Random> _threadLocalRng = new(() => new Random(Guid.NewGuid().GetHashCode()));
        private readonly T min;
        private readonly T max;

        private readonly ILogger _logger;


        public RandomUniformInitializer(T min, T max, ILogger<RandomUniformInitializer<T>>? logger = null)
        {
            this.min = min;
            this.max = max;
            _logger = logger ?? NullLogger<RandomUniformInitializer<T>>.Instance;
        }

        public void Initialize(Tensor<T> tensor)
        {
            tensor.ScalarInPlaceOperation(_ =>
            {
                double val = _threadLocalRng.Value.NextDouble();
                return T.CreateChecked(val) * (max - min) + min;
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
