using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.Initializers
{
    //private readonly ILogger _logger;

    //public HeInitializer(ILogger<HeInitializer<T>>? logger = null)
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

    public class HeInitializer<T> : IInitializer<T>
            where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        //private readonly ThreadLocal<Random> _threadLocalRng = new(() => new Random(Guid.NewGuid().GetHashCode()));
        private readonly ThreadLocal<Random> _threadLocalRng = new(() => new Random(Guid.NewGuid().GetHashCode()));


        private readonly ILogger _logger;

        public HeInitializer(ILogger<HeInitializer<T>>? logger = null)
        {
            _logger = logger ?? NullLogger<HeInitializer<T>>.Instance;
        }


        public void Initialize(Tensor<T> tensor)
        {
            int fanIn = tensor.Rank > 0 ? tensor.ShapeUnsafeRef[0] : 1;
            double stdDev = Math.Sqrt(2.0 / fanIn);
            T stdDevT = T.CreateChecked(stdDev);

            // Layout-safe (handles non-contiguous views).
            tensor.ScalarInPlaceOperation(_ => T.CreateChecked(SampleNormal(_threadLocalRng.Value!)) * stdDevT, OperationType.Other);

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

        private double SampleNormal(Random rng)
        {
            // Box-Muller transform
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
        }

        //public void Initialize(Tensor<T> tensor)
        //{
        //    int fanIn = tensor.ShapeUnsafeRef[0]; // Assuming tensor is 2D: [fanIn, fanOut]
        //    double stdDev = Math.Sqrt(2.0 / fanIn);

        //    tensor.ScalarInPlaceOperation(_ =>
        //    {
        //        // Sample from a normal distribution with mean 0 and stdDev
        //        double u1 = 1.0 - _threadLocalRng.Value.NextDouble(); // (0,1]
        //        double u2 = 1.0 - _threadLocalRng.Value.NextDouble();
        //        double randStdNormal = Math.Sqrt(-2.0 * Math.Log(u1)) *
        //                               Math.Sin(2.0 * Math.PI * u2);
        //        double val = randStdNormal * stdDev;
        //        return T.CreateChecked(val);
        //    });
        //}
    }
}
