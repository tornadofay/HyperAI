/*
 * Developed by: Hani Essam El-Din El-Desokey
 * Date: 2nd Oct 2024
 * 
 * 
 * 
 * Language: c# 11
 * Project Type: class library
 * Objective: generic class for Tensors, project aim to be used in large Tensors like LLMs.
 */


using System.Buffers;
using System.Collections;
using System.Collections.ObjectModel;
using System.Numerics;
using System.Runtime.CompilerServices;
//using System.Numerics.Vectors;

namespace HyperMath.src.Core.Tensor
{


    /// <summary>
    /// A tensor handle/view over optionally shared storage. Tensors are not
    /// disposable; dispose the storage owner (or enclosing <see cref="TensorArena{T}"/>)
    /// instead. An explicit <c>Dispose</c> method is retained temporarily for
    /// source compatibility with the previous ownership model.
    /// </summary>
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        #region Fields and Properties
        //internal readonly T[] data;
        //private readonly int[] shape;
        //private readonly int[] strides;
        //private readonly int totalSize;

        //private readonly bool isRowMajor;
        //private readonly int offset; // New field added
        //private int _trace_take_size = 5;
        //private bool ownsData; // Track ownership of the data array

        //public int[] Shape => (int[])shape.Clone();
        //public int[] Strides => (int[])strides.Clone();
        //public bool IsRowMajor => this.isRowMajor;
       
       // public int TotalSize => totalSize;
        public static int ParallelizationThreshold { get; set; } = 1000;
        //public static BackendType Backend { get; set; } = BackendType.CPU;
        //public int Rank => shape.Length;
        //public int Trace_take_size { get { return _trace_take_size; } set { _trace_take_size = value; } }

        // Tensor handles are not owners. Lifetime is controlled by storage/arena.

        // Track if this is a view/slice of another tensor
        private readonly bool _isView;
        private readonly Tensor<T>? _parent;

        // Opt-in ambient arena. While a TensorArena<T> scope is active, new
        // tensors allocated by dimensions use arena storage instead of owning
        // their own pooled array.
        private static readonly System.Threading.AsyncLocal<TensorArena<T>?> _ambientArena = new();
        internal static TensorArena<T>? AmbientArena => _ambientArena.Value;
        internal static void SetAmbientArena(TensorArena<T>? arena) => _ambientArena.Value = arena;

        // Data storage and properties.
        //
        // Phase 1 of the storage refactor: the backing array lives in a
        // TensorStorage<T> owner so it can be shared by views without making
        // every view responsible for returning pooled memory.
        internal TensorStorage<T> storage = null!;
        internal int offset; // Internal for view creation
        private bool ownsData;



        /// <summary>Memory view over the full backing storage.</summary>
        public Memory<T> Memory => storage.Memory;

        /// <summary>Span view over the full backing storage.</summary>
        internal Span<T> StorageSpan => storage.Span;

        // Shape and strides are kept as arrays internally for performance.
        // The public Shape property returns a defensive copy.
        private readonly int[] shape;
        private readonly int[] strides;

        private int totalSize;
        private bool isRowMajor;
        private const int _trace_take_size = 50;

        

        private static T _minVal = default, _maxVal = default, _epsilon = default;

        public static T Epsilon => _epsilon == default ? (_epsilon = typeof(T) == typeof(float) ? T.CreateChecked(float.Epsilon) :
                                                        typeof(T) == typeof(double) ? T.CreateChecked(double.Epsilon) :
                                                        typeof(T) == typeof(decimal) ? T.CreateChecked(1e-7M) :
                                                        throw new InvalidOperationException($"Epsilon not defined for type {typeof(T)}.")) : _epsilon;

        public static T MaxValue => _maxVal == default ? (_maxVal = typeof(T) == typeof(float) ? T.CreateChecked(float.MaxValue) :
                                                        typeof(T) == typeof(double) ? T.CreateChecked(double.MaxValue) :
                                                        typeof(T) == typeof(decimal) ? T.CreateChecked(decimal.MaxValue) :
                                                        throw new InvalidOperationException($"MaxValue not defined for type {typeof(T)}.")) : _maxVal;

        public static T MinValue => _minVal == default ? (_minVal = typeof(T) == typeof(float) ? T.CreateChecked(float.MinValue) :
                                                        typeof(T) == typeof(double) ? T.CreateChecked(double.MinValue) :
                                                        typeof(T) == typeof(decimal) ? T.CreateChecked(decimal.MinValue) :
                                                        throw new InvalidOperationException($"MinValue not defined for type {typeof(T)}.")) : _minVal;

        public int[] Shape => (int[])shape.Clone();
        public int[] Strides => (int[])strides.Clone();
        internal ReadOnlySpan<int> ShapeReadOnlySpan => shape;
        internal ReadOnlySpan<int> StridesReadOnlySpan => strides;
        internal int[] ShapeUnsafeRef => shape;
        internal int[] StridesUnsafeRef => strides;
        public int Rank => shape.Length;
        public int TotalSize => totalSize;
        public int Offset => this.offset;
        public bool IsRowMajor => isRowMajor;
        public bool IsScalar => Rank == 0 || shape.All(dim => dim == 1);
        public bool IsEmpty => Rank == 0 || shape.Aggregate(1, (a, b) => a * b) == 0;

        /// <summary>
        /// Gets or sets the value of a scalar tensor (rank 0, or every dimension equal to 1).
        /// </summary>
        /// <exception cref="InvalidOperationException">Thrown when the tensor is not a scalar.</exception>
        public T ScalarValue
        {
            get
            {
                //EnsureNotDisposed();
                if (!IsScalar)
                    throw new InvalidOperationException("ScalarValue can only be accessed on a scalar tensor.");
                return storage.Span[offset];
            }
            set
            {
                //EnsureNotDisposed();
                if (!IsScalar)
                    throw new InvalidOperationException("ScalarValue can only be accessed on a scalar tensor.");
                storage.Span[offset] = value;
            }
        }

        //public T[] Data
        //{
        //    get
        //    {
        //        EnsureNotDisposed();
        //        return data;
        //    }
        //}

     

        #endregion

        #region IEnumerable Implementation
        public IEnumerator<T> GetEnumerator()
        {
            //EnsureNotDisposed();

            if (strides.All(s => s == 0))
            {
                // All strides are zero, meaning the tensor is broadcasting a scalar value
                for (int i = 0; i < totalSize; i++)
                {
                    yield return storage.Span[offset];
                }
            }
            else
            {
                // General case
                int[] indices = new int[shape.Length];
                for (int i = 0; i < totalSize; i++)
                {
                    //  ComputeIndicesFromRawIndex(i, indices);
                    indices = GetIndicesFromRawIndex(i);
                    int flatIndex = CalculateFlatIndex(indices);
                    yield return storage.Span[flatIndex];
                }
            }
        }

        //private void ComputeIndicesFromRawIndex(int rawIndex, int[] indices)
        //{
        //    int remaining = rawIndex;
        //    if (isRowMajor)
        //    {
        //        for (int i = shape.Length - 1; i >= 0; i--)
        //        {
        //            indices[i] = remaining % shape[i];
        //            remaining /= shape[i];
        //        }
        //    }
        //    else
        //    {
        //        for (int i = 0; i < shape.Length; i++)
        //        {
        //            indices[i] = remaining % shape[i];
        //            remaining /= shape[i];
        //        }
        //    }
        //}

        IEnumerator IEnumerable.GetEnumerator()
        {
            return GetEnumerator();
        }
        #endregion

    }
}