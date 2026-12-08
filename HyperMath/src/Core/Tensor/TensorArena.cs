using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    /// <summary>
    /// Groups pooled tensor storage for a bounded lifetime.
    ///
    /// Tensors returned by the arena are non-owning views over arena-managed
    /// storage. Disposing an individual tensor only marks that tensor handle as
    /// disposed; call <see cref="Dispose"/> on the arena to return all backing
    /// arrays to the pool and invalidate every tensor created by it.
    /// </summary>
    public sealed class TensorArena<T> : IDisposable
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly List<TensorStorage<T>> _storages = new();
        private readonly object _gate = new();
        private volatile bool _disposed;

        public bool IsDisposed => _disposed;

        public int StorageCount
        {
            get
            {
                lock (_gate)
                {
                    return _storages.Count;
                }
            }
        }

        /// <summary>Rents a zero-filled row-major tensor from this arena.</summary>
        public Tensor<T> Rent(params int[] dimensions)
        {
            return Rent(true, dimensions);
        }

        /// <summary>Rents a zero-filled column-major tensor from this arena.</summary>
        public Tensor<T> RentColumnMajor(params int[] dimensions)
        {
            return Rent(false, dimensions);
        }

        /// <summary>
        /// Rents a tensor with the same shape, strides and layout as
        /// <paramref name="prototype"/>.
        /// </summary>
        public Tensor<T> RentLike(Tensor<T> prototype)
        {
            ArgumentNullException.ThrowIfNull(prototype);
           // prototype.EnsureNotDisposed();
            return Rent(prototype.IsRowMajor, prototype.Shape);
        }

        /// <summary>Rents a zero-filled tensor from this arena.</summary>
        public Tensor<T> Rent(bool isRowMajor, params int[] dimensions)
        {
            ThrowIfDisposed();

            if (dimensions == null || dimensions.Length == 0)
                throw new ArgumentException("Tensor must have at least one dimension.", nameof(dimensions));

            if (dimensions.Any(dim => dim < 0))
                throw new ArgumentException("Each dimension size must be non-negative.", nameof(dimensions));

            int totalSize = dimensions.Aggregate(1, (a, b) => a * b);
            TensorStorage<T> storage = RentStorage(totalSize, clear: true);

            return Tensor<T>.CreateArenaTensor(storage, isRowMajor, dimensions);
        }

        /// <summary>
        /// Makes this arena the ambient allocation target for the current
        /// async/thread flow. Tensors created from dimensions inside the scope
        /// are arena-backed.
        /// </summary>
        public IDisposable BeginScope()
        {
            ThrowIfDisposed();

            TensorArena<T>? previous = Tensor<T>.AmbientArena;
            Tensor<T>.SetAmbientArena(this);
            return new ArenaScope(this, previous);
        }

        internal TensorStorage<T> RentStorage(int size, bool clear)
        {
            ThrowIfDisposed();

            TensorStorage<T> storage = TensorStorage<T>.Rent(size, clear);

            lock (_gate)
            {
                if (_disposed)
                {
                    storage.Dispose();
                    throw new ObjectDisposedException(nameof(TensorArena<T>));
                }

                _storages.Add(storage);
            }

            return storage;
        }

        public void Dispose()
        {
            TensorStorage<T>[] storages;

            lock (_gate)
            {
                if (_disposed)
                    return;

                _disposed = true;
                storages = _storages.ToArray();
                _storages.Clear();
            }

            for (int i = storages.Length - 1; i >= 0; i--)
            {
                storages[i].Dispose();
            }
        }

        private sealed class ArenaScope : IDisposable
        {
            private readonly TensorArena<T> _arena;
            private readonly TensorArena<T>? _previous;
            private bool _disposed;

            public ArenaScope(TensorArena<T> arena, TensorArena<T>? previous)
            {
                _arena = arena;
                _previous = previous;
            }

            public void Dispose()
            {
                if (_disposed)
                    return;

                _disposed = true;

                // If scopes are disposed out of order, only the current owner
                // is allowed to restore the previous arena.
                if (ReferenceEquals(Tensor<T>.AmbientArena, _arena))
                {
                    Tensor<T>.SetAmbientArena(_previous);
                }
            }
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(TensorArena<T>));
        }
    }
}
