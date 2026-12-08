using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.Initializers
{
    public class NormalInitializer<T> : IInitializer<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly T mean;
        private readonly T stdDev;
        private readonly ThreadLocal<Random> random = new ThreadLocal<Random>(() => new Random());

        private readonly ILogger _logger;

        /// <summary>Standard normal initializer (mean=0, stddev=1).</summary>
        public NormalInitializer(ILogger<NormalInitializer<T>>? logger = null)
            : this(T.Zero, T.One, logger)
        {
        }

        /// <summary>Normal initializer with explicit mean/stddev. Use stddev=0 for constant-mean initialization.</summary>
        public NormalInitializer(T mean, T stdDev, ILogger<NormalInitializer<T>>? logger = null)
        {
            this.mean = mean;
            this.stdDev = stdDev;
            _logger = logger ?? NullLogger<NormalInitializer<T>>.Instance;
        }

        public void Initialize(Tensor<T> tensor)
        {
           // tensor.EnsureNotDisposed();
            T[] data = tensor.storage.Array;
            int offset = tensor.offset;
            int totalSize = tensor.TotalSize;

            if (totalSize >= Tensor<T>.ParallelizationThreshold)
            {
                Parallel.For(0, totalSize, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, i =>
                {
                    double value = SampleNormal();
                    data[offset + i] = T.CreateChecked(mean + stdDev * T.CreateChecked(value));
                });
            }
            else
            {
                for (int i = 0; i < totalSize; i++)
                {
                    double value = SampleNormal();
                    data[offset + i] = T.CreateChecked(mean + stdDev * T.CreateChecked(value));
                }
            }

            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Initialize completed with Tensor Shape: [{tensor}], Offset: [{offset}], TotalSize: [{totalSize}]",
                     tensor.GetShapeString(), tensor.offset, tensor.TotalSize);
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Initialize Tensor Sample Values: [{tensor}]", tensor.GetSampleData());
            }
        }

        private double SampleNormal()
        {
            // Box-Muller transform
            double u1 = 1.0 - random.Value.NextDouble();
            double u2 = 1.0 - random.Value.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }
    }
}
