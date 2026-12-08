using System.Collections.Concurrent;
using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private sealed class DimensionResolver
        {
            private readonly struct DimensionCache
            {
                public readonly int[] ResolvedShape;
                public readonly long Timestamp;

                public DimensionCache(int[] shape, long timestamp)
                {
                    ResolvedShape = shape;
                    Timestamp = timestamp;
                }
            }

            private readonly ConcurrentDictionary<int[], DimensionCache> cache = new(new ArrayEqualityComparer());
            private readonly int cacheLifetimeMs;
            private readonly object cleanupLock = new();
            private long lastCleanup;

            public DimensionResolver(int cacheLifetimeMs = 5000)
            {
                this.cacheLifetimeMs = cacheLifetimeMs;
            }

            public int[] ResolveShape(int[] shape)
            {
                if (cache.TryGetValue(shape, out var cached))
                {
                    if (Environment.TickCount64 - cached.Timestamp < cacheLifetimeMs)
                    {
                        return cached.ResolvedShape;
                    }
                }

                var resolved = ResolveShapeInternal(shape);
                cache.TryAdd(shape, new DimensionCache(resolved, Environment.TickCount64));

                // Periodic cleanup of expired entries
                CleanupIfNeeded();

                return resolved;
            }

            private static int[] ResolveShapeInternal(int[] shape)
            {
                if (shape == null) return Array.Empty<int>();

                var resolved = new int[shape.Length];
                int negativeIndex = -1;
                long product = 1;

                // First pass: find negative dimension and calculate product
                for (int i = 0; i < shape.Length; i++)
                {
                    if (shape[i] < -1)
                        throw new ArgumentException($"Invalid negative dimension: {shape[i]} at index {i}");

                    if (shape[i] == -1)
                    {
                        if (negativeIndex != -1)
                            throw new ArgumentException("Multiple negative dimensions found");
                        negativeIndex = i;
                    }
                    else
                    {
                        resolved[i] = shape[i];
                        product *= shape[i];
                    }
                }

                // Handle negative dimension if found
                if (negativeIndex != -1)
                {
                    resolved[negativeIndex] = (int)(product != 0 ? -1 / product : 0);
                }

                return resolved;
            }

            private void CleanupIfNeeded()
            {
                var currentTime = Environment.TickCount64;
                if (currentTime - Interlocked.Read(ref lastCleanup) > cacheLifetimeMs)
                {
                    lock (cleanupLock)
                    {
                        if (currentTime - lastCleanup > cacheLifetimeMs)
                        {
                            var expiredKeys = cache
                                .Where(kvp => currentTime - kvp.Value.Timestamp >= cacheLifetimeMs)
                                .Select(kvp => kvp.Key)
                                .ToList();

                            foreach (var key in expiredKeys)
                            {
                                cache.TryRemove(key, out _);
                            }

                            Interlocked.Exchange(ref lastCleanup, currentTime);
                        }
                    }
                }
            }
        }
    }
}
