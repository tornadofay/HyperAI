using System.Buffers;
using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public Tensor(bool isRowMajor, params int[] dimensions)
        {
            if (dimensions == null || dimensions.Length == 0)
                throw new ArgumentException("Tensor must have at least one dimension.", nameof(dimensions));

            if (dimensions.Any(dim => dim < 0))
                throw new ArgumentException("Each dimension size must be non-negative.", nameof(dimensions));

            this.shape = dimensions.ToArray();
            this.isRowMajor = isRowMajor;
            this.strides = CalculateStrides(this.shape, isRowMajor);
            this.totalSize = this.shape.Aggregate(1, (a, b) => a * b);

            if (this.shape.Any(dim => dim == 0))
            {
                this.totalSize = 0;
            }

            this.storage = AllocateStorage(this.totalSize, clear: true, out bool ownsStorage);
            this.ownsData = ownsStorage;
            this.offset = 0;
            this._isView = false;
            this._parent = null;

        }


        public Tensor(T[] data, int[] shape, int[] strides, int totalSize, bool isRowMajor, bool disposed, int offset)
        {
            this.storage = TensorStorage<T>.Wrap(data);
            ownsData = false; // This tensor does not own the data

            this.shape = shape;
            this.strides = strides;
            this.totalSize = totalSize;
            this.isRowMajor = isRowMajor;
            this.offset = offset;

            this._isView = false;
            this._parent = null;
            _ = disposed; // Compatibility: tensor handles are no longer disposable.

        }

        // Default constructor assumes row-major
        // public Tensor(params int[] dimensions) : this(true, dimensions) { }

        public Tensor(params int[] dimensions) : this(true, dimensions) { }

        public Tensor(T scalarValue)
        {
            this.shape = Array.Empty<int>();
            this.strides = Array.Empty<int>();
            this.totalSize = 1;
            this.storage = AllocateStorage(1, clear: false, out bool ownsStorage);
            this.ownsData = ownsStorage;
            this.storage.Array[0] = scalarValue;
            this.isRowMajor = true;
            this.offset = 0;
            this._isView = false;
            this._parent = null;
        }


        public Tensor(T[] data, int[] shape, int[] strides)
            : this(data, shape, strides,
                   shape.Length == 0 ? 1 : shape.Aggregate(1, (a, b) => a * b),
                   true, false, 0)
        {
        }

        public Tensor(T[] dataArray, int[] dimensions)
        {
            if (dataArray == null)
                throw new ArgumentNullException(nameof(dataArray));
            if (dimensions == null || dimensions.Length == 0)
                throw new ArgumentException("Tensor must have at least one dimension.", nameof(dimensions));

            int computedTotalSize = dimensions.Aggregate(1, (a, b) => a * b);
            if (dataArray.Length != computedTotalSize)
                throw new ArgumentException("Data array size does not match tensor dimensions.", nameof(dataArray));

            storage = TensorStorage<T>.Wrap(dataArray);
            ownsData = false; // Caller supplied the array; this tensor does not own it.

            shape = dimensions.ToArray();
            totalSize = computedTotalSize;
            strides = CalculateStrides(shape, isRowMajor: true);
            isRowMajor = true;
            offset = 0;

            this._isView = false;
            this._parent = null;
        }

        //----
        public Tensor(bool isRowMajor, T[] dataArray, int[] dimensions)
        {
            if (dimensions == null || dimensions.Length == 0)
                throw new ArgumentException("Tensor must have at least one dimension.", nameof(dimensions));
            foreach (var dim in dimensions)
            {
                if (dim < 0)
                    throw new ArgumentException("Each dimension size must be positive.", nameof(dimensions));
            }
            this.isRowMajor = isRowMajor;
            shape = dimensions.ToArray();
            strides = CalculateStrides(shape, isRowMajor);
            totalSize = shape.Aggregate(1, (a, b) => a * b);
            if (shape.Any(dim => dim == 0))
            {
                totalSize = 0;
            }
            storage = AllocateStorage(totalSize, clear: false, out bool ownsStorage);
            ownsData = ownsStorage; // Arena tensors do not own their storage.
            Array.Copy(dataArray, 0, storage.Array, 0, totalSize);
            offset = 0;

            this._isView = false;
            this._parent = null;
        }

        // Factory methods to create column-major tensors
        public static Tensor<T> CreateColumnMajor(params int[] dimensions)
        {
            return new Tensor<T>(false, dimensions);
        }


        public void Fill(T value)
        {
           // EnsureNotDisposed();
            if (totalSize >= ParallelizationThreshold && !T.IsNaN(value)) // Check for NaN and skip Parallelization if true.
            {
                Parallel.For(offset, offset + totalSize, i => storage.Span[i] = value);
            }
            else
            {
                Span<T> span = storage.Span;
                for (int i = offset; i < offset + totalSize; i++)
                {
                    span[i] = value;
                }
            }
        }

        public static Tensor<T> ZerosLike(Tensor<T> tensor)
        {
           // tensor.EnsureNotDisposed();

            int totalSize = tensor.TotalSize;
            TensorStorage<T> zeroStorage = AllocateStorage(totalSize, clear: true, out bool ownsStorage);

            int[] newShape = tensor.Shape;  // Shape returns a defensive copy
            int[] newStrides = (int[])tensor.strides.Clone();
            return new Tensor<T>(zeroStorage, newShape, newStrides, totalSize, tensor.isRowMajor, 0, ownsStorage);
        }

        /// <summary>
        /// Creates a tensor that takes ownership of an array rented from
        /// <see cref="ArrayPool{T}"/>. The array is returned to the pool when
        /// the tensor is disposed.
        /// </summary>
        private static TensorStorage<T> AllocateStorage(int size, bool clear, out bool ownsStorage)
        {
            TensorArena<T>? arena = AmbientArena;
            if (arena != null)
            {
                ownsStorage = false;
                return arena.RentStorage(size, clear);
            }

            ownsStorage = true;
            return TensorStorage<T>.Rent(size, clear);
        }

        internal static Tensor<T> FromRentedArray(T[] array, int[] shape, int[] strides, int totalSize, bool isRowMajor, int offset = 0)
        {
            TensorArena<T>? arena = AmbientArena;
            if (arena != null)
            {
                TensorStorage<T> arenaStorage = arena.RentStorage(totalSize, clear: false);
                if (totalSize > 0)
                {
                    Array.Copy(array, arenaStorage.Array, totalSize);
                }

                if (array.Length > 0)
                {
                    ArrayPool<T>.Shared.Return(array, clearArray: true);
                }

                return new Tensor<T>(arenaStorage, shape, strides, totalSize, isRowMajor, offset, ownsStorage: false);
            }

            return new Tensor<T>(TensorStorage<T>.AdoptPooled(array), shape, strides, totalSize, isRowMajor, offset);
        }

        /// <summary>
        /// Creates a tensor whose storage is owned by a <see cref="TensorArena{T}"/>.
        /// The tensor itself is non-owning; disposing it does not invalidate
        /// sibling tensors from the same arena.
        /// </summary>
        internal static Tensor<T> CreateArenaTensor(TensorStorage<T> storage, bool isRowMajor, int[] dimensions)
        {
            if (dimensions == null || dimensions.Length == 0)
                throw new ArgumentException("Tensor must have at least one dimension.", nameof(dimensions));

            if (dimensions.Any(dim => dim < 0))
                throw new ArgumentException("Each dimension size must be non-negative.", nameof(dimensions));

            int[] shape = dimensions.ToArray();
            int totalSize = shape.Aggregate(1, (a, b) => a * b);
            int[] strides = CalculateStrides(shape, isRowMajor);

            return new Tensor<T>(storage, shape, strides, totalSize, isRowMajor, 0, ownsStorage: false);
        }

        // Internal constructor for tensors that own a freshly-created storage.
        internal Tensor(TensorStorage<T> storage, int[] shape, int[] strides, int totalSize, bool isRowMajor, int offset)
            : this(storage, shape, strides, totalSize, isRowMajor, offset, ownsStorage: true)
        {
        }

        internal Tensor(TensorStorage<T> storage, int[] shape, int[] strides, int totalSize, bool isRowMajor, int offset, bool ownsStorage)
        {
            this.storage = storage;
            this.shape = shape;
            this.strides = strides;
            this.totalSize = totalSize;
            this.isRowMajor = isRowMajor;
            this.offset = offset;

            this.ownsData = ownsStorage;
            this._isView = false;
            this._parent = null;
        }

        // Constructor for creating a view/slice. Views share the storage of
        // their parent (or wrap a supplied array when it is not the same array).
        private Tensor(TensorStorage<T> storage, int[] shape, int[] strides, int totalSize, bool isRowMajor, int offset, Tensor<T> parent)
        {
            this.storage = storage;
            this.shape = shape;
            this.strides = strides;
            this.totalSize = totalSize;
            this.isRowMajor = isRowMajor;
            this.offset = offset;

            this.ownsData = false; // Views don't own their data
            this._isView = true;
            this._parent = parent;
        }

        public Tensor<T> CreateView(T[] data, int[] shape, int[] strides, int totalSize, int offset)
        {
            // Shared-storage view when the caller passes this tensor's own
            // buffer. External copies are wrapped in a non-pooled storage.
            TensorStorage<T> viewStorage = ReferenceEquals(data, this.storage.Array)
                ? this.storage
                : TensorStorage<T>.Wrap(data);

            return new Tensor<T>(viewStorage, shape, strides, totalSize, this.isRowMajor, offset, this);
        }

        /// <summary>
        /// Creates a view that shares this tensor's storage.
        /// </summary>
        public Tensor<T> CreateView(int[] shape, int[] strides, int totalSize, int offset)
        {
            return new Tensor<T>(storage, shape, strides, totalSize, this.isRowMajor, offset, this);
        }

        /// <summary>
        /// Creates a view that shares this tensor's storage. Used by reshape,
        /// transpose, squeeze, expand and permute operations.
        /// </summary>
        internal Tensor<T> CreateSharedView(int[] shape, int[] strides, int totalSize, int offset)
        {
            return new Tensor<T>(storage, shape, strides, totalSize, this.isRowMajor, offset, this);
        }
    }
}
