using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private sealed class BroadcastingMetrics
        {
            private readonly ConcurrentDictionary<string, long> operationCounts = new();
            private readonly ConcurrentDictionary<string, Stopwatch> timers = new();

            public void IncrementOperation(string operation)
            {
                operationCounts.AddOrUpdate(operation, 1, (_, count) => count + 1);
            }

            public void StartTimer(string operation)
            {
                var timer = new Stopwatch();
                timer.Start();
                timers.AddOrUpdate(operation, timer, (_, existing) =>
                {
                    existing.Restart();
                    return existing;
                });
            }

            public void StopTimer(string operation)
            {
                if (timers.TryGetValue(operation, out var timer))
                {
                    timer.Stop();
                }
            }

            public BroadcastingMetricsSnapshot GetSnapshot()
            {
                return new BroadcastingMetricsSnapshot(
                    operationCounts.ToDictionary(kv => kv.Key, kv => kv.Value),
                    timers.ToDictionary(kv => kv.Key, kv => kv.Value.ElapsedMilliseconds)
                );
            }
        }

        public readonly struct BroadcastingMetricsSnapshot
        {
            public IReadOnlyDictionary<string, long> OperationCounts { get; }
            public IReadOnlyDictionary<string, long> OperationTimes { get; }

            internal BroadcastingMetricsSnapshot(
                IReadOnlyDictionary<string, long> counts,
                IReadOnlyDictionary<string, long> times)
            {
                OperationCounts = counts;
                OperationTimes = times;
            }
        }
    }
}
