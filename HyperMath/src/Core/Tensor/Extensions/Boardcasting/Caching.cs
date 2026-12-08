using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        // Thread-safe LRU cache implementation
        private sealed class LruCache<TKey, TValue> where TKey : notnull
        {
            private readonly int capacity;
            private readonly Dictionary<TKey, (TValue Value, LinkedListNode<TKey> Node)> cache;
            private readonly LinkedList<TKey> lruList;
            private readonly object syncLock = new();

            public LruCache(int capacity)
            {
                this.capacity = capacity;
                this.cache = new();
                this.lruList = new();
            }

            public bool TryGet(TKey key, out TValue value)
            {
                lock (syncLock)
                {
                    if (cache.TryGetValue(key, out var entry))
                    {
                        lruList.Remove(entry.Node);
                        lruList.AddFirst(entry.Node);
                        value = entry.Value;
                        return true;
                    }
                    value = default!;
                    return false;
                }
            }

            public void Add(TKey key, TValue value)
            {
                lock (syncLock)
                {
                    if (cache.TryGetValue(key, out var existing))
                    {
                        lruList.Remove(existing.Node);
                        cache.Remove(key);
                    }
                    else if (cache.Count >= capacity)
                    {
                        var last = lruList.Last!;
                        lruList.RemoveLast();
                        cache.Remove(last.Value);
                    }

                    var node = lruList.AddFirst(key);
                    cache.Add(key, (value, node));
                }
            }
        }

        private readonly record struct BroadcastCacheKey
        {
            private readonly int[] ShapeA;
            private readonly int[] ShapeB;
            private readonly int PrecomputedHash;

            public BroadcastCacheKey(int[] shapeA, int[] shapeB)
            {
                ShapeA = shapeA;
                ShapeB = shapeB;
                PrecomputedHash = ComputeHash(shapeA, shapeB);
            }

            private static int ComputeHash(int[] shapeA, int[] shapeB)
            {
                // FNV-1a hash for better distribution
                const int FNV_PRIME = 16777619;
                const int FNV_OFFSET = unchecked((int)2166136261);

                int hash = FNV_OFFSET;
                for (int i = 0; i < shapeA.Length; i++)
                {
                    hash = unchecked((hash ^ shapeA[i]) * FNV_PRIME);
                }
                for (int i = 0; i < shapeB.Length; i++)
                {
                    hash = unchecked((hash ^ shapeB[i]) * FNV_PRIME);
                }
                return hash;
            }

            public override int GetHashCode() => PrecomputedHash;
        }
    }
}
