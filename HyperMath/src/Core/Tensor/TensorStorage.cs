using System.Buffers;

namespace HyperMath.src.Core.Tensor
{
    /// <summary>
    /// Owns the backing array for one or more <see cref="Tensor{T}"/> instances.
    ///
    /// Storage ownership model:
    /// - the storage object owns the pooled array;
    /// - a <see cref="Tensor{T}"/> can share this storage with views;
    /// - only the tensor that owns the storage (<c>ownsData == true</c>) is
    ///   allowed to dispose it;
    /// - a finalizer returns pooled arrays for owner tensors that are abandoned.
    /// </summary>
    internal sealed class TensorStorage<T> : IDisposable
    {
        private int _disposed;
        private T[] _array;
        private Memory<T> _memory;

        /// <summary>The backing array. Set to an empty array after disposal.</summary>
        public T[] Array
        {
            get
            {
                ThrowIfDisposed();
                return _array;
            }
        }

        /// <summary>Memory view over the backing storage.</summary>
        public Memory<T> Memory
        {
            get
            {
                ThrowIfDisposed();
                return _memory;
            }
        }

        /// <summary>Span view over the backing storage.</summary>
        public Span<T> Span
        {
            get
            {
                ThrowIfDisposed();
                return _memory.Span;
            }
        }

        /// <summary>True when the array came from <see cref="ArrayPool{T}"/>.</summary>
        public bool IsPooled { get; }

        public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

        internal void ThrowIfDisposed()
        {
            if (IsDisposed)
                throw new ObjectDisposedException(nameof(TensorStorage<T>), "Cannot access tensor storage that has been disposed.");
        }

        private TensorStorage(T[] array, bool isPooled)
        {
            _array = array ?? throw new ArgumentNullException(nameof(array));
            _memory = _array;
            IsPooled = isPooled;
        }

        /// <summary>
        /// Rents a pooled array. The storage becomes the owner and will return
        /// the array to the pool when disposed.
        /// </summary>
        public static TensorStorage<T> Rent(int size, bool clear = true)
        {
            if (size <= 0)
            {
                // ArrayPool.Rent(0) is not useful and returning Array.Empty<T>
                // to the pool is invalid, so use a non-pooled empty storage.
                return new TensorStorage<T>(System.Array.Empty<T>(), isPooled: false);
            }

            T[] array = ArrayPool<T>.Shared.Rent(size);
            if (clear)
            {
                System.Array.Clear(array, 0, size);
            }

            return new TensorStorage<T>(array, isPooled: true);
        }

        /// <summary>
        /// Wraps an array supplied by the caller. The storage does not own the
        /// array and will never return it to a pool.
        /// </summary>
        public static TensorStorage<T> Wrap(T[] array)
        {
            return new TensorStorage<T>(array, isPooled: false);
        }

        /// <summary>
        /// Takes ownership of an array that was rented from
        /// <see cref="ArrayPool{T}"/>. The storage will return it to the pool
        /// when disposed.
        /// </summary>
        public static TensorStorage<T> AdoptPooled(T[] array)
        {
            return new TensorStorage<T>(array, isPooled: true);
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
            {
                return;
            }

            GC.SuppressFinalize(this);

            T[] array = _array;
            _array = System.Array.Empty<T>();
            _memory = Memory<T>.Empty;

            if (IsPooled && array.Length > 0)
            {
                // Return without clearing for performance. Pooled buffers may contain stale
                // values; callers must request/perform clearing when they need zeroed memory.
                ArrayPool<T>.Shared.Return(array, clearArray: false);
            }
        }

        // Safety net for owner tensors that are never explicitly disposed.
        // Arena-backed storages are normally returned by TensorArena.Dispose;
        // this finalizer only runs when the storage itself becomes unreachable.
        ~TensorStorage() => Dispose();
    }
}
