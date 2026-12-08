using System.Buffers;
using System.Collections.ObjectModel;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        // Thread-safe caching for index padding and small dimensions
        private static readonly ThreadLocal<LruCache<int, int[]>> IndexPaddingCache = new(() => new LruCache<int, int[]>(capacity: 100));
        private static readonly ReadOnlyCollection<ReadOnlyCollection<int>> SmallDimensionCache = Array.AsReadOnly(Enumerable.Range(0, 8).Select(i => Array.AsReadOnly(Enumerable.Range(0, i).ToArray())).ToArray());
        private static readonly ReadOnlyCollection<int> ScalarIndices = Array.AsReadOnly(new[] { 0 });

        //  private static readonly ThreadLocal<LruCache<int, int[]>> IndexPaddingCache = new(() => new LruCache<int, int[]>(capacity: 100));
        // Add a constant for common small dimensions to avoid array allocations
        //  private static readonly int[][] SmallDimensionCache = Enumerable.Range(0, 8).Select(i => Enumerable.Range(0, i).ToArray()).ToArray();
        // Cache frequently used scalar indices
        //   private static readonly int[] ScalarIndices = { 0 };

        //public T this[params int[] indices]
        //{
        //    [MethodImpl(MethodImplOptions.AggressiveInlining)]
        //    get
        //    {
        //        ValidateIndexOperation(indices); 
        //        int flatIndex = CalculateFlatIndex(indices);
        //        return data[flatIndex]; 
        //    }
        //    [MethodImpl(MethodImplOptions.AggressiveInlining)]
        //    set
        //    {
        //        ValidateIndexOperation(indices);
        //        int flatIndex = CalculateFlatIndex(indices);
        //        data[flatIndex] = value;
        //    }
        //}

        //public T this[ReadOnlySpan<int> indices]
        //{
        //    [MethodImpl(MethodImplOptions.AggressiveInlining)]
        //    get
        //    {
        //        ValidateIndexOperation(indices);
        //        int flatIndex = CalculateFlatIndex(indices);
        //        return data[flatIndex];
        //    }
        //    [MethodImpl(MethodImplOptions.AggressiveInlining)]
        //    set
        //    {
        //        ValidateIndexOperation(indices);
        //        int flatIndex = CalculateFlatIndex(indices);
        //        data[flatIndex] = value;
        //    }
        //}

        public T[] Data
        {
            get
            {
                storage.ThrowIfDisposed();
                return ToArray();
            }
        }

        // Indexer with improved validation and performance
        public T this[params int[] indices]
        {
            get
            {
                storage.ThrowIfDisposed();
                ValidateIndices(indices);
                return storage.Span[CalculateFlatIndex(indices)];
            }
            set
            {
                storage.ThrowIfDisposed();
                ValidateIndices(indices);
                storage.Span[CalculateFlatIndex(indices)] = value;
            }
        }



        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void ValidateIndices(int[] indices)
        {
            if (indices == null)
                throw new ArgumentNullException(nameof(indices), "Indices array cannot be null");

            int targetRank = shape.Length;
            int effectiveIndexLength = Math.Min(indices.Length, targetRank);

            // Handle scalar case explicitly
            if (IsScalar)
            {
                if (indices.Length > 0)
                    throw new ArgumentException("Indices provided for a scalar tensor.");
                return;
            }

            if (indices.Length == 0 && !IsScalar)
                throw new ArgumentException("Empty indices array provided for non-scalar tensor");



            for (int i = 0; i < effectiveIndexLength; i++)
            {
                int index = indices[i];
                int dim = shape[targetRank - effectiveIndexLength + i];

                // Allow indexing into size-1 (broadcast) dimensions
                if (dim > 1 && (index < -dim || index >= dim))
                    throw new ArgumentOutOfRangeException(nameof(indices), $"Index {index} is out of bounds for dimension {targetRank - effectiveIndexLength + i} with size {dim}");
            }
        }

        //private void ValidateIndices(int[] indices)
        //{
        //    if (indices == null)
        //        throw new ArgumentNullException(nameof(indices), "Indices array cannot be null");
        //    if (indices.Length == 0 && !IsScalar)
        //        throw new ArgumentException("Empty indices array provided for non-scalar tensor");

        //    // Check each individual index against the shape
        //    int targetRank = shape.Length;
        //    int effectiveIndexLength = Math.Min(indices.Length, targetRank); // Consider broadcasting

        //    for (int i = 0; i < effectiveIndexLength; i++)
        //    {
        //        int index = indices[i];
        //        int dim = shape[targetRank - effectiveIndexLength + i]; // Account for broadcasting

        //        if (dim != 1 && (index < -dim || index >= dim))  // Allow indexing into broadcast dimensions
        //        {
        //            throw new IndexOutOfRangeException($"Index {index} is out of bounds for dimension {i} with size {dim}");
        //        }
        //    }

        //}


        //[MethodImpl(MethodImplOptions.AggressiveInlining)]
        //private void ValidateIndexOperation(int[] indices)
        //{
        //    EnsureNotDisposed();
        //    if (indices == null)
        //        throw new ArgumentNullException(nameof(indices), "Indices array cannot be null");
        //    if (indices.Length == 0 && !IsScalar)
        //        throw new ArgumentException("Empty indices array provided for non-scalar tensor");
        //}

        //[MethodImpl(MethodImplOptions.AggressiveInlining)]
        //private void ValidateIndexOperation(ReadOnlySpan<int> indices)
        //{
        //    EnsureNotDisposed();
        //    if (indices.IsEmpty && !IsScalar)
        //        throw new ArgumentException("Empty indices provided for non-scalar tensor");
        //}

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int CalculateFlatIndex(int[] indices)
        {
            if (IsScalar) return offset;

            int flatIndex = offset;
            int targetRank = shape.Length;
            int effectiveIndexLength = Math.Min(indices.Length, targetRank);

            if (isRowMajor)
            {
                for (int i = 0; i < effectiveIndexLength; i++)
                {
                    int index = indices[i];
                    int dim = shape[targetRank - effectiveIndexLength + i];
                    if (dim > 1)  // Skip broadcast dimensions in calculation
                    {
                        int normalizedIndex = index < 0 ? index + dim : index;
                        flatIndex += normalizedIndex * strides[targetRank - effectiveIndexLength + i];
                    }
                }
            }
            else // Column-major
            {
                for (int i = 0; i < effectiveIndexLength; i++)
                {
                    int index = indices[i];
                    int dim = shape[i]; // Direct mapping for column-major
                    if (dim > 1) //Skip broadcast dimensions
                    {
                        int normalizedIndex = index < 0 ? index + dim : index;
                        flatIndex += normalizedIndex * strides[i];
                    }
                }
            }

            return flatIndex;
        }

        // private int CalculateFlatIndex(int[] indices)
        //{
        //    if (IsScalar) return offset;  // Handle scalar case directly

        //    int flatIndex = offset;
        //    int targetRank = shape.Length;
        //    int effectiveIndexLength = Math.Min(indices.Length, targetRank); // Consider broadcasting

        //    if (isRowMajor)
        //    {
        //        for (int i = 0; i < effectiveIndexLength; i++)
        //        {
        //            int index = indices[i];
        //            int dim = shape[targetRank - effectiveIndexLength + i]; // Account for broadcasting
        //            if (dim != 1) // Skip broadcast dimensions
        //            {
        //                int normalizedIndex = index < 0 ? index + dim : index; // Normalize negative index
        //                flatIndex += normalizedIndex * strides[targetRank - effectiveIndexLength + i];
        //            }
        //        }
        //    }
        //    else // Column-major
        //    {

        //        for (int i = 0; i < effectiveIndexLength; i++)
        //        {
        //            int index = indices[i];
        //            int dim = shape[i]; // In column-major, direct mapping
        //            if (dim != 1) // Skip broadcast dimensions
        //            {
        //                int normalizedIndex = index < 0 ? index + dim : index; // Normalize negative index
        //                flatIndex += normalizedIndex * strides[i];
        //            }
        //        }
        //    }

        //    return flatIndex;
        //}

        //[MethodImpl(MethodImplOptions.AggressiveInlining)]
        //public int CalculateFlatIndex(int[] indices)
        //{
        //    // Handle scalar tensors specially
        //    if (IsScalar)
        //        return offset;

        //    // Get effective indices (padded/truncated to match tensor rank)
        //    int[] effectiveIndices = GetEffectiveIndices(indices);

        //    return GetFlatIndex(effectiveIndices, strides, offset, shape, isRowMajor);
        //}

        //[MethodImpl(MethodImplOptions.AggressiveInlining)]
        //private int CalculateFlatIndex(ReadOnlySpan<int> indices)
        //{
        //    // Handle scalar tensors specially
        //    if (IsScalar)
        //        return offset;

        //    // Get effective indices (padded/truncated to match tensor rank)
        //    Span<int> effectiveIndices = stackalloc int[shape.Length];
        //    GetEffectiveIndicesSpan(indices, effectiveIndices);

        //    return GetFlatIndex(effectiveIndices.ToArray(), strides, offset, shape, isRowMajor);
        //}

        //[MethodImpl(MethodImplOptions.AggressiveInlining)]
        //private void GetEffectiveIndicesSpan(ReadOnlySpan<int> indices, Span<int> effectiveIndices)
        //{
        //    if (indices.Length == effectiveIndices.Length)
        //    {
        //        indices.CopyTo(effectiveIndices);
        //    }
        //    else if (indices.Length > effectiveIndices.Length)
        //    {
        //        indices.Slice(indices.Length - effectiveIndices.Length).CopyTo(effectiveIndices);
        //    }
        //    else
        //    {
        //        indices.CopyTo(effectiveIndices.Slice(effectiveIndices.Length - indices.Length));
        //    }

        //    NormalizeIndicesSpan(effectiveIndices, shape);
        //}

        // [MethodImpl(MethodImplOptions.AggressiveInlining)]
        //private static void NormalizeIndicesSpan(Span<int> indices, ReadOnlyCollection<int> tensorShape)
        //{
        //    for (int i = 0; i < indices.Length; i++)
        //    {
        //        ref int index = ref indices[i];
        //        int dim = tensorShape[i];

        //        // Skip normalization for broadcast dimensions
        //        if (dim == 1) continue;

        //        // Handle negative indices
        //        if (index < 0)
        //            index += dim;

        //        // Bounds checking
        //        if ((uint)index >= (uint)dim)
        //        {
        //            throw new IndexOutOfRangeException(
        //                $"Index {index} is out of bounds for dimension {i} with size {dim}");
        //        }
        //    }
        //}

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private int[] GetEffectiveIndices(ReadOnlySpan<int> indices)
        {
            int targetRank = shape.Length;

            // Optimized for common cases
            if (indices.Length == targetRank)
            {
                int[] normalizedIndices = indices.ToArray();
                NormalizeIndices(normalizedIndices, shape);
                return normalizedIndices;
            }
            if (IsScalar)
                return new int[0]; // Scalar tensor needs no indices

            // Pad or truncate as needed. Use ArrayPool for large allocations.
            int[] effectiveIndices = ArrayPool<int>.Shared.Rent(targetRank);
            try
            {
                if (indices.Length > targetRank)
                    indices.Slice(indices.Length - targetRank).CopyTo(effectiveIndices);
                else
                {
                    indices.CopyTo(effectiveIndices.AsSpan(targetRank - indices.Length));
                    effectiveIndices.AsSpan(0, targetRank - indices.Length).Fill(0);
                }
                NormalizeIndices(effectiveIndices, shape);
                return effectiveIndices;

            }
            finally
            {
                ArrayPool<int>.Shared.Return(effectiveIndices);
            }

        }

        //private int[] GetEffectiveIndices(ReadOnlySpan<int> indices) // Use Span<int>
        //{
        //    int targetRank = shape.Length;

        //    // Quick return for common cases
        //    if (indices.Length == targetRank)
        //    {
        //        int[] normalizedIndices = new int[targetRank]; // Allocate array for result
        //        NormalizeIndices(indices, normalizedIndices, this.shape); // Modify NormalizeIndices to use Span<int> and int[] output
        //        return normalizedIndices;

        //    }
        //    if (IsScalar)
        //    {
        //        return ScalarIndices.ToArray(); // ToArray() is necessary here to maintain original design
        //    }

        //    if (targetRank <= 7 && indices.IsEmpty)
        //    {
        //        return SmallDimensionCache[targetRank].ToArray(); // ToArray() necessary here as well
        //    }



        //    // Handle padding/truncating using ArrayPool and Span<T>
        //    int[] paddedIndices = ArrayPool<int>.Shared.Rent(targetRank);
        //    try
        //    {
        //        Span<int> paddedIndicesSpan = paddedIndices.AsSpan(0, targetRank);
        //        if (indices.Length > targetRank)
        //        {
        //            indices.Slice(indices.Length - targetRank).CopyTo(paddedIndicesSpan);
        //        }
        //        else
        //        {
        //            indices.CopyTo(paddedIndicesSpan.Slice(targetRank - indices.Length));
        //            paddedIndicesSpan.Slice(0, targetRank - indices.Length).Fill(0);  // Explicitly fill with 0
        //        }

        //        NormalizeIndices(paddedIndicesSpan, paddedIndices, this.shape); // Normalize in-place

        //        return paddedIndices;

        //    }
        //    catch
        //    {
        //        ArrayPool<int>.Shared.Return(paddedIndices); // Return to pool on exception
        //        throw; // Re-throw the exception
        //    }



        //}

        //private int[] GetEffectiveIndices(int[] indices)
        //{
        //    int targetRank = shape.Length;

        //    // Quick return for common cases
        //    if (indices.Length == targetRank)
        //        return NormalizeIndices(indices, shape);
        //    if (IsScalar)
        //        return ScalarIndices;
        //    if (targetRank <= 7 && indices.Length == 0)
        //        return SmallDimensionCache[targetRank];

        //    // Try to get cached padding array
        //    var cache = IndexPaddingCache.Value!;
        //    if (!cache.TryGet(targetRank, out var paddedIndices))
        //    {
        //        paddedIndices = new int[targetRank];
        //        cache.Add(targetRank, paddedIndices);
        //    }
        //    Array.Clear(paddedIndices, 0, paddedIndices.Length);

        //    // Optimize common cases
        //    if (indices.Length > targetRank)
        //    {
        //        Buffer.BlockCopy(indices, (indices.Length - targetRank) * sizeof(int),
        //                       paddedIndices, 0, targetRank * sizeof(int));
        //    }
        //    else
        //    {
        //        Buffer.BlockCopy(indices, 0, paddedIndices,
        //                       (targetRank - indices.Length) * sizeof(int),
        //                       indices.Length * sizeof(int));
        //    }

        //    return NormalizeIndices(paddedIndices, shape);
        //}

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void NormalizeIndices(int[] indices, int[] shape)
        {
            for (int i = 0; i < indices.Length; i++)
            {
                int index = indices[i];
                int dim = shape[i];

                if (dim > 1) // Only normalize for non-broadcast dimensions
                {
                    if (index < -dim || index >= dim)
                        throw new IndexOutOfRangeException($"Index {index} out of range for dimension {i} with size {dim}");

                    if (index < 0)
                        indices[i] = index + dim;
                }
                // Broadcast dimensions are implicitly 0, so no need to change anything here.
            }
        }

        //private static void NormalizeIndices(ReadOnlySpan<int> indices, int[] output, ReadOnlyCollection<int> shape)
        //{

        //    int targetRank = output.Length;
        //    int effectiveIndexLength = Math.Min(indices.Length, targetRank); // Consider broadcasting

        //    for (int i = 0; i < effectiveIndexLength; i++)
        //    {
        //        int index = indices[i];
        //        int dim = shape[targetRank - effectiveIndexLength + i]; // Account for broadcasting

        //        if (dim != 1) //Only normalize indices for non-broadcast dimensions.
        //        {
        //            int normalizedIndex = index < 0 ? index + dim : index;
        //            if (normalizedIndex < 0 || normalizedIndex >= dim) // Bounds check
        //            {
        //                throw new IndexOutOfRangeException(
        //                    $"Index {index} is out of bounds for dimension {targetRank - effectiveIndexLength + i} with size {dim}");
        //            }
        //            output[targetRank - effectiveIndexLength + i] = normalizedIndex;
        //        }
        //        else //Handle broadcast dimensions
        //        {
        //            output[targetRank - effectiveIndexLength + i] = 0;
        //        }

        //    }

        //    //Fill any remaining values with 0 for padding
        //    if (effectiveIndexLength < targetRank)
        //    {
        //        for (int i = 0; i < targetRank - effectiveIndexLength; i++)
        //        {
        //            output[i] = 0;
        //        }
        //    }

        //}

        //private static int[] NormalizeIndices(int[] indices, int[] tensorShape)
        //{
        //    for (int i = 0; i < indices.Length; i++)
        //    {
        //        int index = indices[i];
        //        int dim = tensorShape[i];

        //        // Skip normalization for broadcast dimensions
        //        if (dim == 1) continue;

        //        // Handle negative indices
        //        if (index < 0)
        //            index += dim;

        //        // Bounds checking
        //        if (index < 0 || index >= dim)
        //        {
        //            throw new IndexOutOfRangeException(
        //                $"Index {indices[i]} is out of bounds for dimension {i} with size {dim}");
        //        }

        //        indices[i] = index;
        //    }
        //    return indices;
        //}

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int GetFlatIndex(int[] indices, int[] strides, int offset, int[] tensorShape, bool isRowMajor)
        {
            int flatIndex = offset;
            int rank = indices.Length;

            if (isRowMajor)
            {
                // Unroll the first few iterations for better performance
                switch (rank)
                {
                    case >= 4:
                        if (tensorShape[0] > 1) flatIndex += indices[0] * strides[0];
                        if (tensorShape[1] > 1) flatIndex += indices[1] * strides[1];
                        if (tensorShape[2] > 1) flatIndex += indices[2] * strides[2];
                        if (tensorShape[3] > 1) flatIndex += indices[3] * strides[3];

                        // Process remaining dimensions
                        for (int i = 4; i < rank; i++)
                        {
                            if (tensorShape[i] > 1)
                                flatIndex += indices[i] * strides[i];
                        }
                        break;

                    case 3:
                        if (tensorShape[0] > 1) flatIndex += indices[0] * strides[0];
                        if (tensorShape[1] > 1) flatIndex += indices[1] * strides[1];
                        if (tensorShape[2] > 1) flatIndex += indices[2] * strides[2];
                        break;

                    case 2:
                        if (tensorShape[0] > 1) flatIndex += indices[0] * strides[0];
                        if (tensorShape[1] > 1) flatIndex += indices[1] * strides[1];
                        break;

                    case 1:
                        if (tensorShape[0] > 1) flatIndex += indices[0] * strides[0];
                        break;
                }
            }
            else // Column-major order
            {
                // Similar unrolling for column-major order
                switch (rank)
                {
                    case >= 4:
                        if (tensorShape[rank - 1] > 1) flatIndex += indices[rank - 1] * strides[rank - 1];
                        if (tensorShape[rank - 2] > 1) flatIndex += indices[rank - 2] * strides[rank - 2];
                        if (tensorShape[rank - 3] > 1) flatIndex += indices[rank - 3] * strides[rank - 3];
                        if (tensorShape[rank - 4] > 1) flatIndex += indices[rank - 4] * strides[rank - 4];

                        // Process remaining dimensions
                        for (int i = rank - 5; i >= 0; i--)
                        {
                            if (tensorShape[i] > 1)
                                flatIndex += indices[i] * strides[i];
                        }
                        break;

                    case 3:
                        if (tensorShape[2] > 1) flatIndex += indices[2] * strides[2];
                        if (tensorShape[1] > 1) flatIndex += indices[1] * strides[1];
                        if (tensorShape[0] > 1) flatIndex += indices[0] * strides[0];
                        break;

                    case 2:
                        if (tensorShape[1] > 1) flatIndex += indices[1] * strides[1];
                        if (tensorShape[0] > 1) flatIndex += indices[0] * strides[0];
                        break;

                    case 1:
                        if (tensorShape[0] > 1) flatIndex += indices[0] * strides[0];
                        break;
                }
            }

            return flatIndex;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private int[] GetIndicesFromRawIndex(int rawIndex)
        {
            if (rawIndex < 0)
                throw new ArgumentOutOfRangeException(nameof(rawIndex), "Raw index cannot be negative");

            if (IsScalar)
                return new[] { 0 };

            long total = shape.Aggregate(1L, (acc, dim) => acc * Math.Max(1, dim));
            if (rawIndex >= total)
                throw new ArgumentOutOfRangeException(nameof(rawIndex),
                    $"Raw index {rawIndex} exceeds tensor size {total}");

            return UnflattenIndex(rawIndex, shape, isRowMajor);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void GetIndicesFromRawIndex(int rawIndex, int[] indices)
        {
            if (rawIndex < 0)
                throw new ArgumentOutOfRangeException(nameof(rawIndex), "Raw index cannot be negative");
            if (IsScalar)
            {
                if (indices.Length > 0) indices[0] = 0;
                return;
            }

            UnflattenIndex(rawIndex, shape, isRowMajor, indices);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int[] UnflattenIndex(int flatIndex, int[] shape, bool isRowMajor)
        {
            if (shape == null || shape.Length == 0)
                return Array.Empty<int>();
            if (shape.Length == 1 && shape[0] == 1)
                return new[] { 0 };

            var indices = new int[shape.Length];
            UnflattenIndex(flatIndex, shape, isRowMajor, indices);
            return indices;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TryIncrementIndex(int[] indices, int[] shape, bool isRowMajor)
        {
            if (isRowMajor)
            {
                for (int d = indices.Length - 1; d >= 0; d--)
                {
                    if (shape[d] <= 1) { indices[d] = 0; continue; }
                    indices[d]++;
                    if (indices[d] < shape[d]) return true;
                    indices[d] = 0;
                }
            }
            else
            {
                for (int d = 0; d < indices.Length; d++)
                {
                    if (shape[d] <= 1) { indices[d] = 0; continue; }
                    indices[d]++;
                    if (indices[d] < shape[d]) return true;
                    indices[d] = 0;
                }
            }
            return false;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void UnflattenIndex(int flatIndex, int[] shape, bool isRowMajor, int[] indices)
        {
            if (shape == null || shape.Length == 0)
                return;

            if (shape.Length == 1 && shape[0] == 1)
            {
                if (indices.Length > 0) indices[0] = 0;
                return;
            }

            int rank = shape.Length;
            long remainingIndex = flatIndex;

            if (isRowMajor)
            {
                for (int i = rank - 1; i >= 0; i--)
                {
                    if (shape[i] > 1)
                    {
                        indices[i] = (int)(remainingIndex % shape[i]);
                        remainingIndex /= shape[i];
                    }
                    else
                    {
                        indices[i] = 0;
                    }
                }
            }
            else
            {
                for (int i = 0; i < rank; i++)
                {
                    if (shape[i] > 1)
                    {
                        indices[i] = (int)(remainingIndex % shape[i]);
                        remainingIndex /= shape[i];
                    }
                    else
                    {
                        indices[i] = 0;
                    }
                }
            }
        }
        //private static int[] UnflattenIndex(int flatIndex, int[] shape, bool isRowMajor)
        //{
        //    if (shape == null || shape.Length == 0)
        //        return Array.Empty<int>();

        //    // Handle scalar case
        //    if (shape.Length == 1 && shape[0] == 1)
        //        return new[] { 0 };

        //    var indices = new int[shape.Length];
        //    long remainingIndex = flatIndex;

        //    try
        //    {
        //        if (isRowMajor)
        //        {
        //            // Unroll first few iterations for common tensor ranks
        //            switch (shape.Length)
        //            {
        //                case >= 4:
        //                    {
        //                        long stride3 = shape[3];
        //                        long stride2 = stride3 * shape[2];
        //                        long stride1 = stride2 * shape[1];

        //                        indices[0] = (int)(remainingIndex / stride1);
        //                        remainingIndex %= stride1;
        //                        indices[1] = (int)(remainingIndex / stride2);
        //                        remainingIndex %= stride2;
        //                        indices[2] = (int)(remainingIndex / stride3);
        //                        remainingIndex %= stride3;
        //                        indices[3] = (int)remainingIndex;

        //                        // Handle remaining dimensions
        //                        for (int i = 4; i < shape.Length; i++)
        //                        {
        //                            if (shape[i] > 1)
        //                            {
        //                                indices[i] = (int)(remainingIndex % shape[i]);
        //                                remainingIndex /= shape[i];
        //                            }
        //                        }
        //                    }
        //                    break;

        //                case 3:
        //                    {
        //                        long stride2 = shape[2];
        //                        long stride1 = stride2 * shape[1];

        //                        indices[0] = (int)(remainingIndex / stride1);
        //                        remainingIndex %= stride1;
        //                        indices[1] = (int)(remainingIndex / stride2);
        //                        indices[2] = (int)(remainingIndex % stride2);
        //                    }
        //                    break;

        //                case 2:
        //                    indices[0] = (int)(remainingIndex / shape[1]);
        //                    indices[1] = (int)(remainingIndex % shape[1]);
        //                    break;

        //                case 1:
        //                    indices[0] = (int)remainingIndex;
        //                    break;
        //            }
        //        }
        //        else // Column-major
        //        {
        //            // Similar unrolling for column-major order
        //            switch (shape.Length)
        //            {
        //                case >= 4:
        //                    {
        //                        long stride3 = shape[shape.Length - 4];
        //                        long stride2 = stride3 * shape[shape.Length - 3];
        //                        long stride1 = stride2 * shape[shape.Length - 2];

        //                        indices[shape.Length - 1] = (int)(remainingIndex / stride1);
        //                        remainingIndex %= stride1;
        //                        indices[shape.Length - 2] = (int)(remainingIndex / stride2);
        //                        remainingIndex %= stride2;
        //                        indices[shape.Length - 3] = (int)(remainingIndex / stride3);
        //                        remainingIndex %= stride3;
        //                        indices[shape.Length - 4] = (int)remainingIndex;

        //                        // Handle remaining dimensions
        //                        for (int i = shape.Length - 5; i >= 0; i--)
        //                        {
        //                            if (shape[i] > 1)
        //                            {
        //                                indices[i] = (int)(remainingIndex % shape[i]);
        //                                remainingIndex /= shape[i];
        //                            }
        //                        }
        //                    }
        //                    break;

        //                case 3:
        //                    {
        //                        long stride2 = shape[0];
        //                        long stride1 = stride2 * shape[1];

        //                        indices[2] = (int)(remainingIndex / stride1);
        //                        remainingIndex %= stride1;
        //                        indices[1] = (int)(remainingIndex / stride2);
        //                        indices[0] = (int)(remainingIndex % stride2);
        //                    }
        //                    break;

        //                case 2:
        //                    indices[1] = (int)(remainingIndex / shape[0]);
        //                    indices[0] = (int)(remainingIndex % shape[0]);
        //                    break;

        //                case 1:
        //                    indices[0] = (int)remainingIndex;
        //                    break;
        //            }
        //        }

        //        return indices;
        //    }
        //    catch (Exception ex)
        //    {
        //        throw new InvalidOperationException(
        //            $"Error unflattening index {flatIndex} for shape [{string.Join(",", shape)}]", ex);
        //    }
        //}

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int[] CalculateStrides(int[] shape, bool isRowMajor)
        {
            if (shape == null || shape.Length == 0)
                return Array.Empty<int>();

            if (shape.Length == 1 && shape[0] == 1)
                return new[] { 1 };

            var strides = new int[shape.Length];
            try
            {
                if (isRowMajor)
                {
                    int stride = 1;
                    for (int i = shape.Length - 1; i >= 0; i--)
                    {
                        strides[i] = stride;
                        stride *= Math.Max(1, shape[i]);
                    }
                }
                else
                {
                    int stride = 1;
                    for (int i = 0; i < shape.Length; i++)
                    {
                        strides[i] = stride;
                        stride *= Math.Max(1, shape[i]);
                    }
                }
                return strides;

            }
            catch (OverflowException)
            {
                throw new ArgumentException(
                    $"Shape [{string.Join(",", shape)}] results in strides that exceed maximum array size");
            }
        }

        //private static int[] CalculateStrides(int[] shape, bool isRowMajor)
        //{
        //    if (shape == null || shape.Length == 0)
        //        return Array.Empty<int>();

        //    // Handle scalar case
        //    if (shape.Length == 1 && shape[0] == 1)
        //        return new[] { 1 };

        //    var strides = new int[shape.Length];
        //    try
        //    {
        //        if (isRowMajor)
        //        {
        //            // Unroll first few iterations for common tensor ranks
        //            switch (shape.Length)
        //            {
        //                case >= 4:
        //                    checked
        //                    {
        //                        int stride = 1;
        //                        for (int i = shape.Length - 1; i >= 0; i--)
        //                        {
        //                            strides[i] = stride;
        //                            stride *= Math.Max(1, shape[i]);
        //                        }
        //                    }
        //                    break;

        //                case 3:
        //                    strides[2] = 1;
        //                    strides[1] = Math.Max(1, shape[2]);
        //                    strides[0] = strides[1] * Math.Max(1, shape[1]);
        //                    break;

        //                case 2:
        //                    strides[1] = 1;
        //                    strides[0] = Math.Max(1, shape[1]);
        //                    break;

        //                case 1:
        //                    strides[0] = 1;
        //                    break;
        //            }
        //        }
        //        else // Column-major
        //        {
        //            // Similar unrolling for column-major order
        //            switch (shape.Length)
        //            {
        //                case >= 4:
        //                    checked
        //                    {
        //                        int stride = 1;
        //                        for (int i = 0; i < shape.Length; i++)
        //                        {
        //                            strides[i] = stride;
        //                            stride *= Math.Max(1, shape[i]);
        //                        }
        //                    }
        //                    break;

        //                case 3:
        //                    strides[0] = 1;
        //                    strides[1] = Math.Max(1, shape[0]);
        //                    strides[2] = strides[1] * Math.Max(1, shape[1]);
        //                    break;

        //                case 2:
        //                    strides[0] = 1;
        //                    strides[1] = Math.Max(1, shape[0]);
        //                    break;

        //                case 1:
        //                    strides[0] = 1;
        //                    break;
        //            }
        //        }

        //        return strides;
        //    }
        //    catch (OverflowException)
        //    {
        //        throw new ArgumentException(
        //            $"Shape [{string.Join(",", shape)}] results in strides that exceed maximum array size");
        //    }
        //}

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private int CalculateResultIndex(int[] indices, int axis, int[] newStrides)
        {
            if (indices == null)
                throw new ArgumentNullException(nameof(indices));
            if (newStrides == null)
                throw new ArgumentNullException(nameof(newStrides));

            int resultIndex = 0;
            int currentDim = 0;

            // Handle scalar case
            if (IsScalar)
                return 0;

            for (int i = 0; i < indices.Length; i++)
            {
                if (i == axis)
                    continue;

                int index = indices[i];
                // Handle broadcasting
                if (shape[i] == 1)
                    index = 0;

                resultIndex += index * newStrides[currentDim++];
            }

            return resultIndex;
        }

        public (Tensor<T> MaxValues, Tensor<T> MaxIndices) MaxWithIndices(int axis)
        {
            //EnsureNotDisposed();

            axis = NormalizeAxis(axis); // Use helper method to normalize axis

            // Handle empty or scalar tensor
            if (IsEmpty)
                throw new InvalidOperationException("Cannot compute max along axis of empty tensor");

            if (IsScalar)
                return (CloneAsTensor(), new Tensor<T>(T.Zero)); // Simplified scalar handling

            if (shape[axis] == 0)  // Check after NormalizeAxis and before allocating result arrays.
                throw new InvalidOperationException("Cannot compute max along an axis with size zero");



            // Calculate result shape by removing the reduction axis
            List<int> resultShapeList = new(); // Use List<T> for dynamic building
            for (int i = 0; i < shape.Length; i++)
            {
                if (i != axis)
                    resultShapeList.Add(shape[i]);
            }

            int[] resultShape = resultShapeList.ToArray(); // int[]
            int[] resultStrides = CalculateStrides(resultShape, isRowMajor); // Calculate strides
            int resultSize = resultShape.Length > 0 ? resultShape.Aggregate(1, (a, b) => checked(a * b)) : 1; // Handle scalar result case correctly

            T[] maxValuesData = ArrayPool<T>.Shared.Rent(resultSize); // ArrayPool for result data
            T[] maxIndicesData = ArrayPool<T>.Shared.Rent(resultSize);



            // Optimized parallel processing
            if (resultSize >= ParallelizationThreshold)
            {
                Parallel.For(0, resultSize, resultIndex =>
                {
                    ProcessMaxElement(resultIndex, axis, resultShape, maxValuesData, maxIndicesData);
                });
            }
            else // Sequential processing
            {
                for (int i = 0; i < resultSize; i++)
                {
                    ProcessMaxElement(i, axis, resultShape, maxValuesData, maxIndicesData);
                }
            }



            // Create result tensors that own their data
            var maxValuesTensor = FromRentedArray(maxValuesData, resultShape, resultStrides, resultSize, isRowMajor, 0);
            var maxIndicesTensor = FromRentedArray(maxIndicesData, resultShape, resultStrides, resultSize, isRowMajor, 0);
            return (maxValuesTensor, maxIndicesTensor);
        }

        //public (Tensor<T> MaxValues, Tensor<T> MaxIndices) MaxWithIndices(int axis)
        //{
        //    EnsureNotDisposed();

        //    // Handle negative axis
        //    if (axis < 0)
        //        axis += shape.Length;

        //    if (axis < 0 || axis >= shape.Length)
        //        throw new ArgumentOutOfRangeException(nameof(axis),
        //            $"Axis {axis} is out of bounds for tensor of rank {shape.Length}");

        //    // Handle empty tensor
        //    if (IsEmpty)
        //        throw new InvalidOperationException("Cannot compute max along axis of empty tensor");

        //    // Handle scalar tensor
        //    if (IsScalar)
        //        //return (Clone(), new Tensor<T>(new[] { T.Zero }));
        //        return (CloneAsTensor(), new Tensor<T>(new T[] { T.Zero }, new[] { 1 }));

        //    if (shape[axis] == 0)
        //        throw new InvalidOperationException("Cannot compute max along an axis with size zero");

        //    // Calculate result shape by removing the reduction axis
        //    int[] resultShape = new int[shape.Length - 1];
        //    for (int i = 0, j = 0; i < shape.Length; i++)
        //    {
        //        if (i != axis)
        //            resultShape[j++] = shape[i];
        //    }

        //    // Handle case where result would be scalar
        //    if (resultShape.Length == 0)
        //        resultShape = new[] { 1 };

        //    var resultStrides = CalculateStrides(resultShape, isRowMajor);
        //    var resultSize = resultShape.Aggregate(1, (a, b) => checked(a * b));

        //    // Preallocate result arrays
        //    T[] maxValuesData = new T[resultSize];
        //    T[] maxIndicesData = new T[resultSize];

        //    // Process each element in the result tensor
        //    if (resultSize >= ParallelizationThreshold)
        //    {
        //        Parallel.For(0, resultSize, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount },
        //            localInit: () => (T.NegativeInfinity, -1),
        //            body: (resultIndex, state, localMax) =>
        //            {
        //                var currentMax = ProcessMaxElement(resultIndex, axis, resultShape, maxValuesData, maxIndicesData, localMax);
        //                return currentMax;
        //            },
        //            localFinally: localMax => { });
        //    }
        //    else
        //    {
        //        for (int i = 0; i < resultSize; i++)
        //        {
        //            ProcessMaxElement(i, axis, resultShape, maxValuesData, maxIndicesData, (T.NegativeInfinity, -1));
        //        }
        //    }

        //    return (
        //        new Tensor<T>(maxValuesData, resultShape),
        //        new Tensor<T>(maxIndicesData, resultShape)
        //    );
        //}

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void ProcessMaxElement(int resultIndex, int axis, int[] resultShape, T[] maxValuesData, T[] maxIndicesData)
        {
            var resultIndices = UnflattenIndex(resultIndex, resultShape, isRowMajor); // Correctly use resultShape
            var fullIndices = new int[shape.Length];
            int targetIdx = 0;

            for (int i = 0; i < shape.Length; i++)
            {
                if (i == axis)
                    continue;
                fullIndices[i] = resultIndices[targetIdx++];
            }

            // Initialize per-result-element max (do not reuse state across elements).
            T maxVal = default!;
            int maxIdx = -1;

            for (int i = 0; i < shape[axis]; i++)
            {
                fullIndices[axis] = i;
                T value = this[fullIndices]; // Use indexer for data access
                if (maxIdx == -1 || value.CompareTo(maxVal) > 0)
                {
                    maxVal = value;
                    maxIdx = i;
                }
            }

            maxValuesData[resultIndex] = maxVal;
            maxIndicesData[resultIndex] = T.CreateChecked(maxIdx);
        }


        // Helper struct for local state in parallel processing
        private struct MaxData<U>
        {
            public U MaxValue { get; set; }
            public int MaxIndex { get; set; }

            public MaxData(U maxValue, int maxIndex)
            {
                MaxValue = maxValue;
                MaxIndex = maxIndex;
            }
        }

        //private (T max, int index) ProcessMaxElement(int resultIndex, int axis, int[] resultShape, T[] maxValuesData, T[] maxIndicesData, (T max, int index) localMax)
        //{
        //    var resultIndices = UnflattenIndex(resultIndex, resultShape, isRowMajor);
        //    var fullIndices = new int[shape.Length];
        //    int targetIdx = 0;

        //    // Map result indices to original tensor indices
        //    for (int i = 0; i < shape.Length; i++)
        //    {
        //        if (i == axis)
        //            continue;
        //        fullIndices[i] = resultIndices[targetIdx++];
        //    }

        //    T maxVal = localMax.max;
        //    int maxIdx = localMax.index;

        //    // Find max along the specified axis
        //    for (int idx = 0; idx < shape[axis]; idx++)
        //    {
        //        fullIndices[axis] = idx;
        //        int flatIndex = GetFlatIndex(fullIndices, strides, offset, shape, isRowMajor);
        //        T currentVal = data[flatIndex];

        //        if (maxIdx == -1 || currentVal.CompareTo(maxVal) > 0)
        //        {
        //            maxVal = currentVal;
        //            maxIdx = idx;
        //        }
        //    }

        //    maxValuesData[resultIndex] = maxVal;
        //    maxIndicesData[resultIndex] = T.CreateChecked(maxIdx);

        //    return (maxVal, maxIdx);
        //}

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private int CalculateReducedIndex(int[] indices, int axis, int[] resultStrides, bool keepDims)
        {
            if (indices == null)
                throw new ArgumentNullException(nameof(indices));
            if (resultStrides == null)
                throw new ArgumentNullException(nameof(resultStrides));

            // Handle scalar case
            if (IsScalar)
                return offset;

            try
            {
                // Normalize axis and validate
                axis = axis < 0 ? axis + shape.Length : axis;
                if ((uint)axis >= (uint)shape.Length)
                    throw new ArgumentOutOfRangeException(nameof(axis),
                        $"Axis {axis} is out of bounds for tensor of rank {shape.Length}");

                // Get effective indices with proper rank
                int[] effectiveIndices = GetEffectiveIndices(indices);

                // Calculate result shape and validate stride length
                int resultRank = keepDims ? shape.Length : shape.Length - 1;
                if (resultStrides.Length != resultRank)
                    throw new ArgumentException(
                        $"Result strides length {resultStrides.Length} does not match expected rank {resultRank}");

                // Optimize for common cases
                if (resultRank <= 4)
                {
                    return CalculateReducedIndexSmall(effectiveIndices, axis, resultStrides, keepDims);
                }

                return CalculateReducedIndexLarge(effectiveIndices, axis, resultStrides, keepDims);
            }
            catch (Exception ex) when (ex is not ArgumentException &&
                                     ex is not IndexOutOfRangeException)
            {
                throw new InvalidOperationException(
                    $"Error calculating reduced index for indices [{string.Join(",", indices)}] " +
                    $"with axis {axis} and keepDims={keepDims}", ex);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private int CalculateReducedIndexSmall(int[] indices, int axis, int[] resultStrides, bool keepDims)
        {
            int resultIndex = 0;
            int strideIndex = 0;

            // Unrolled loop for small dimensions (up to 4D)
            for (int i = 0; i < Math.Min(4, shape.Length); i++)
            {
                if (!keepDims && i == axis)
                    continue;

                int idx = indices[i];
                if (shape[i] == 1)
                {
                    idx = 0;
                }
                else
                {
                    idx = idx < 0 ? idx + shape[i] : idx;
                    if ((uint)idx >= (uint)shape[i])
                        throw new IndexOutOfRangeException(
                            $"Index {indices[i]} is out of bounds for dimension {i} with size {shape[i]}");
                }

                if (keepDims && i == axis)
                    idx = 0;

                resultIndex += idx * resultStrides[strideIndex++];
            }

            return resultIndex;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private int CalculateReducedIndexLarge(int[] indices, int axis, int[] resultStrides, bool keepDims)
        {
            int resultIndex = 0;
            int strideIndex = 0;

            // Use SIMD if available for larger dimensions
            if (Vector.IsHardwareAccelerated && shape.Length >= Vector<int>.Count)
            {
                // Implementation for SIMD processing of indices
                // Note: This would need careful implementation to handle the axis skipping
                // and keepDims logic correctly
            }

            // Fallback to regular loop for remaining elements
            for (int i = 0; i < shape.Length; i++)
            {
                if (!keepDims && i == axis)
                    continue;

                int idx = indices[i];
                if (shape[i] == 1)
                {
                    idx = 0;
                }
                else
                {
                    idx = idx < 0 ? idx + shape[i] : idx;
                    if ((uint)idx >= (uint)shape[i])
                        throw new IndexOutOfRangeException(
                            $"Index {indices[i]} is out of bounds for dimension {i} with size {shape[i]}");
                }

                if (keepDims && i == axis)
                    idx = 0;

                resultIndex += idx * resultStrides[strideIndex++];
            }

            return resultIndex;
        }

        private class LruCache1<TKey, TValue> where TKey : notnull
        {
            private readonly int capacity;
            private readonly Dictionary<TKey, TValue> cache;
            private readonly LinkedList<TKey> lruList;

            public LruCache1(int capacity)
            {
                this.capacity = capacity;
                this.cache = new Dictionary<TKey, TValue>(capacity);
                this.lruList = new LinkedList<TKey>();
            }

            public bool TryGet(TKey key, out TValue value)
            {
                lock (cache)
                {
                    if (cache.TryGetValue(key, out value))
                    {
                        // Move to front of LRU list
                        lruList.Remove(key);
                        lruList.AddFirst(key);
                        return true;
                    }
                    value = default!;
                    return false;
                }
            }

            public void Add(TKey key, TValue value)
            {
                lock (cache)
                {
                    if (cache.Count >= capacity)
                    {
                        // Remove least recently used item
                        var lru = lruList.Last!.Value;
                        cache.Remove(lru);
                        lruList.RemoveLast();
                    }

                    cache[key] = value;
                    lruList.AddFirst(key);
                }
            }
        }

    }
}

