using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public Tensor<T> MatMulSimple(Tensor<T> other)
        {
            //EnsureNotDisposed();
          //  other.EnsureNotDisposed();

            if (Rank != 2 || other.Rank != 2)
                throw new InvalidOperationException("MatMulSimple requires both tensors to be 2D.");

            int m = shape[0];          // Rows in A
            int n = shape[1];          // Columns in A
            int p = other.shape[1];    // Columns in B

            if (n != other.shape[0])    // Columns in A must match rows in B
                throw new InvalidOperationException("Inner dimensions must match for MatMulSimple.");

            var result = new Tensor<T>(m, p);

            ReadOnlySpan<T> dataA = storage.Span;
            ReadOnlySpan<T> dataB = other.storage.Span;
            Span<T> dataResult = result.storage.Span;

            int aOff = this.offset;
            int bOff = other.offset;
            int aStride0 = strides[0];
            int aStride1 = strides[1];
            int bStride0 = other.strides[0];
            int bStride1 = other.strides[1];

            // Perform standard matrix multiplication
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < p; j++)
                {
                    T sum = T.Zero;
                    for (int k = 0; k < n; k++)
                    {
                        sum += dataA[aOff + i * aStride0 + k * aStride1] * dataB[bOff + k * bStride0 + j * bStride1];
                    }
                    dataResult[i * p + j] = sum;
                }
            }

            return result;
        }

        public Tensor<T> MatMul(Tensor<T> other)
        {
            //EnsureNotDisposed();
          //  other.EnsureNotDisposed();

            // Handle vector-vector multiplication (dot product)
            if (Rank == 1 && other.Rank == 1)
            {
                if (shape[0] != other.shape[0])
                    throw new InvalidOperationException("Shapes are not aligned for dot product.");

                T sum = T.Zero;
                ReadOnlySpan<T> aSpan = storage.Span;
                ReadOnlySpan<T> bSpan = other.storage.Span;
                int aOff = offset; int bOff = other.offset;
                int aS = strides[0]; int bS = other.strides[0];
                for (int i = 0; i < shape[0]; i++)
                {
                    sum += aSpan[aOff + i * aS] * bSpan[bOff + i * bS];
                }
                return new Tensor<T>(sum);
            }

            // Handle matrix-vector multiplication
            if (Rank == 2 && other.Rank == 1)
            {
                if (shape[1] != other.shape[0])
                    throw new InvalidOperationException("Inner dimensions must match for MatMul.");

                int m1 = shape[0];
                int n1 = shape[1];
                Tensor<T> result1 = new Tensor<T>(m1);
                ReadOnlySpan<T> aSpan = storage.Span;
                ReadOnlySpan<T> bSpan = other.storage.Span;
                Span<T> rSpan = result1.storage.Span;
                int aOff = offset; int bOff = other.offset;
                int aS0 = strides[0]; int aS1 = strides[1];
                int bS0 = other.strides[0];
                for (int i = 0; i < m1; i++)
                {
                    T sum = T.Zero;
                    int aRow = aOff + i * aS0;
                    for (int k1 = 0; k1 < n1; k1++)
                    {
                        sum += aSpan[aRow + k1 * aS1] * bSpan[bOff + k1 * bS0];
                    }
                    rSpan[i] = sum;
                }
                return result1;
            }

            // Handle vector-matrix multiplication
            if (Rank == 1 && other.Rank == 2)
            {
                if (shape[0] != other.shape[0])
                    throw new InvalidOperationException("Inner dimensions must match for MatMul.");

                int n1 = shape[0];
                int p1 = other.shape[1];
                Tensor<T> result1 = new Tensor<T>(p1);
                ReadOnlySpan<T> aSpan = storage.Span;
                ReadOnlySpan<T> bSpan = other.storage.Span;
                Span<T> rSpan = result1.storage.Span;
                int aOff = offset; int bOff = other.offset;
                int aS0 = strides[0];
                int bS0 = other.strides[0]; int bS1 = other.strides[1];
                for (int j = 0; j < p1; j++)
                {
                    T sum = T.Zero;
                    for (int k1 = 0; k1 < n1; k1++)
                    {
                        sum += aSpan[aOff + k1 * aS0] * bSpan[bOff + k1 * bS0 + j * bS1];
                    }
                    rSpan[j] = sum;
                }
                return result1;
            }

            // Expand dimensions to 2 if needed
            Tensor<T> a = this;
            Tensor<T> b = other;

            if (Rank == 1)
            {
                a = Reshape(1, shape[0]);
            }

            if (other.Rank == 1)
            {
                b = other.Reshape(other.shape[0], 1);
            }

            // Now proceed with general case

            // Compute batch shapes
            int[] aBatchShape = a.shape.Take(a.Rank - 2).ToArray();
            int[] bBatchShape = b.shape.Take(b.Rank - 2).ToArray();
            int[] resultBatchShape = BroadcastShapes(aBatchShape, bBatchShape).ToArray();

            int m = a.shape[a.Rank - 2];
            int n = a.shape[a.Rank - 1];
            int k = b.shape[b.Rank - 2];
            int p = b.shape[b.Rank - 1];

            if (n != k)
                throw new InvalidOperationException("Inner dimensions must match for MatMul.");

            int[] resultShape = resultBatchShape.Concat(new int[] { m, p }).ToArray();
            Tensor<T> result = new Tensor<T>(resultShape);

            int batchSize = resultBatchShape.Length == 0 ? 1 : resultBatchShape.Aggregate(1, (x, y) => x * y);

            if (batchSize >= ParallelizationThreshold)
            {
                Parallel.For(0, batchSize, () => new int[resultBatchShape.Length], (batchIndex, _, batchIndices) =>
                {
                    PerformBatchMatMul(batchIndex, m, n, p, resultBatchShape, result, a, b, batchIndices);
                    return batchIndices;
                }, _ => { });
            }
            else
            {
                var batchIndices = new int[resultBatchShape.Length];
                for (int batchIndex = 0; batchIndex < batchSize; batchIndex++)
                {
                    PerformBatchMatMul(batchIndex, m, n, p, resultBatchShape, result, a, b, batchIndices);
                }
            }

            // Adjust result shape if tensors were reshaped
            if (this.Rank == 1 && other.Rank == 2)
            {
                // Result shape should be (p,)
                return result.Reshape(result.shape.Skip(result.shape.Length - 1).ToArray());
            }
            else if (this.Rank == 2 && other.Rank == 1)
            {
                // Result shape should be (m,)
                return result.Reshape(result.shape.SkipLast(1).ToArray());
            }
            else if (this.Rank == 1 && other.Rank == 1)
            {
                // Result is scalar
                return new Tensor<T>(result[0, 0]);
            }
            else
            {
                return result;
            }
        }

        // Helper method to perform batched matrix multiplication
        private void PerformBatchMatMul(int batchIndex, int m, int n, int p, int[] resultBatchShape, Tensor<T> result, Tensor<T> a, Tensor<T> b, int[]? batchIndicesBuffer = null)
        {
            // Batch indices must be derived from the batch shape, not from this
            // tensor's full shape (which also contains the matrix dimensions).
            int[] batchIndices = batchIndicesBuffer ?? new int[resultBatchShape.Length];
            UnflattenIndex(batchIndex, resultBatchShape, isRowMajor, batchIndices);

            int aBatchOffset = a.GetBatchOffset(batchIndices, a.strides);
            int bBatchOffset = b.GetBatchOffset(batchIndices, b.strides);
            int resultBatchOffset = result.GetBatchOffset(batchIndices, result.strides);

            int aS0 = a.strides[a.Rank - 2]; int aS1 = a.strides[a.Rank - 1];
            int bS0 = b.strides[b.Rank - 2]; int bS1 = b.strides[b.Rank - 1];
            int rS0 = result.strides[result.Rank - 2]; int rS1 = result.strides[result.Rank - 1];

            // Fast path: contiguous row-major inner matrices (common case).
            // Uses ikj loop (cache-friendly) + Vector<T> over j.
            bool contiguous =
                aS1 == 1 && aS0 == n &&
                bS1 == 1 && bS0 == p &&
                rS1 == 1 && rS0 == p;

            if (contiguous)
            {
                MatMulContiguous(m, n, p, aBatchOffset, bBatchOffset, resultBatchOffset, a, b, result);
                return;
            }

            // Fallback: pack non-contiguous batch matrices into contiguous buffers and reuse SIMD kernel.
            {
                T[] aBuf = System.Buffers.ArrayPool<T>.Shared.Rent(m * n);
                T[] bBuf = System.Buffers.ArrayPool<T>.Shared.Rent(n * p);
                T[] rBuf = System.Buffers.ArrayPool<T>.Shared.Rent(m * p);
                try
                {
                    var aSrc = a.storage.Array;
                    var bSrc = b.storage.Array;
                    var rDst = result.storage.Array;

                    for (int i = 0; i < m; i++)
                    {
                        int aRowSrc = aBatchOffset + i * aS0;
                        int aRowDst = i * n;
                        for (int k = 0; k < n; k++) aBuf[aRowDst + k] = aSrc[aRowSrc + k * aS1];
                    }
                    for (int k = 0; k < n; k++)
                    {
                        int bRowSrc = bBatchOffset + k * bS0;
                        int bRowDst = k * p;
                        for (int j = 0; j < p; j++) bBuf[bRowDst + j] = bSrc[bRowSrc + j * bS1];
                    }

                    MatMulContiguousArrays(m, n, p, 0, 0, 0, aBuf, bBuf, rBuf, clearResult: true);

                    for (int i = 0; i < m; i++)
                    {
                        int rRowSrc = i * p;
                        int rRowDst = resultBatchOffset + i * rS0;
                        for (int j = 0; j < p; j++) rDst[rRowDst + j * rS1] = rBuf[rRowSrc + j];
                    }
                }
                finally
                {
                    System.Buffers.ArrayPool<T>.Shared.Return(aBuf);
                    System.Buffers.ArrayPool<T>.Shared.Return(bBuf);
                    System.Buffers.ArrayPool<T>.Shared.Return(rBuf);
                }
            }
        }

        private static void MatMulContiguous(int m, int n, int p, int aOffset, int bOffset, int rOffset, Tensor<T> a, Tensor<T> b, Tensor<T> result)
        {
            MatMulContiguousArrays(m, n, p, aOffset, bOffset, rOffset, a.storage.Array, b.storage.Array, result.storage.Array, clearResult: true);
        }

        private static void MatMulContiguousArrays(int m, int n, int p, int aOffset, int bOffset, int rOffset, T[] aArr, T[] bArr, T[] rArr, bool clearResult)
        {

            // Clear result block (ikj accumulates).
            if (clearResult)
                Array.Clear(rArr, rOffset, m * p);

            long work = (long)m * n * p;
            int vecSize = Vector<T>.Count;
            bool useVector = Vector<T>.IsSupported && vecSize > 1 && p >= vecSize;

            if (work >= ParallelizationThreshold)
            {
                Parallel.For(0, m, i =>
                {
                    int aRow = aOffset + i * n;
                    int rRow = rOffset + i * p;
                    if (useVector)
                    {
                        for (int k = 0; k < n; k++)
                        {
                            T aik = aArr[aRow + k];
                            if (aik.Equals(T.Zero)) continue;
                            int bRow = bOffset + k * p;
                            var aikVec = new Vector<T>(aik);
                            int j = 0;
                            for (; j <= p - vecSize; j += vecSize)
                            {
                                var acc = new Vector<T>(rArr, rRow + j);
                                acc += aikVec * new Vector<T>(bArr, bRow + j);
                                acc.CopyTo(rArr, rRow + j);
                            }
                            for (; j < p; j++)
                                rArr[rRow + j] += aik * bArr[bRow + j];
                        }
                    }
                    else
                    {
                        for (int k = 0; k < n; k++)
                        {
                            T aik = aArr[aRow + k];
                            int bRow = bOffset + k * p;
                            for (int j = 0; j < p; j++)
                                rArr[rRow + j] += aik * bArr[bRow + j];
                        }
                    }
                });
            }
            else
            {
                for (int i = 0; i < m; i++)
                {
                    int aRow = aOffset + i * n;
                    int rRow = rOffset + i * p;
                    if (useVector)
                    {
                        for (int k = 0; k < n; k++)
                        {
                            T aik = aArr[aRow + k];
                            if (aik.Equals(T.Zero)) continue;
                            int bRow = bOffset + k * p;
                            var aikVec = new Vector<T>(aik);
                            int j = 0;
                            for (; j <= p - vecSize; j += vecSize)
                            {
                                var acc = new Vector<T>(rArr, rRow + j);
                                acc += aikVec * new Vector<T>(bArr, bRow + j);
                                acc.CopyTo(rArr, rRow + j);
                            }
                            for (; j < p; j++)
                                rArr[rRow + j] += aik * bArr[bRow + j];
                        }
                    }
                    else
                    {
                        for (int k = 0; k < n; k++)
                        {
                            T aik = aArr[aRow + k];
                            int bRow = bOffset + k * p;
                            for (int j = 0; j < p; j++)
                                rArr[rRow + j] += aik * bArr[bRow + j];
                        }
                    }
                }
            }
        }

        public Tensor<T> MatMulBatchOffset(Tensor<T> other)
        {
            //EnsureNotDisposed();
          //  other.EnsureNotDisposed();

            // Validate ranks
            if (this.Rank < 2 || other.Rank < 2)
                throw new InvalidOperationException("MatMul requires tensors with at least 2 dimensions.");

            // Compute batch shapes
            int[] batchShapeA = this.shape.Take(this.Rank - 2).ToArray();
            int[] batchShapeB = other.shape.Take(other.Rank - 2).ToArray();

            // Broadcast batch shapes
            int[] resultBatchShape = BroadcastShapes(batchShapeA, batchShapeB).ToArray();

            // Verify inner dimensions match
            int aLastDim = this.shape[this.Rank - 1];
            int bSecondLastDim = other.shape[other.Rank - 2];
            if (aLastDim != bSecondLastDim)
                throw new InvalidOperationException($"Inner dimensions do not match: {aLastDim} != {bSecondLastDim}");

            // Compute result shape
            int m = this.shape[this.Rank - 2];
            int n = other.shape[other.Rank - 1];
            int[] resultShape = resultBatchShape.Concat(new int[] { m, n }).ToArray();

            // Initialize result tensor
            Tensor<T> result = new Tensor<T>(resultShape);

            // Compute batch sizes
            int batchSize = resultBatchShape.Aggregate(1, (x, y) => x * y);

            // Perform batch matrix multiplication
            var batchIndices = new int[resultBatchShape.Length];
            for (int batchIndex = 0; batchIndex < batchSize; batchIndex++)
            {
                UnflattenIndex(batchIndex, resultBatchShape, isRowMajor, batchIndices);

                // Compute batch offsets for A and B
                int batchOffsetA = ComputeBatchOffset(batchIndices, batchShapeA, this.strides);
                int batchOffsetB = ComputeBatchOffset(batchIndices, batchShapeB, other.strides);

                // Compute batch offset for result
                int batchOffsetResult = ComputeBatchOffset(batchIndices, resultBatchShape, result.strides);

                // Matrix multiply for current batch
                for (int i = 0; i < m; i++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        T sum = T.Zero;
                        for (int l = 0; l < aLastDim; l++)
                        {
                            int aIndex = this.offset + batchOffsetA
                                         + i * this.strides[this.Rank - 2]
                                         + l * this.strides[this.Rank - 1];

                            int bIndex = other.offset + batchOffsetB
                                         + l * other.strides[other.Rank - 2]
                                         + j * other.strides[other.Rank - 1];

                            sum += this.storage.Span[aIndex] * other.storage.Span[bIndex];
                        }
                        int resultIndex = result.offset + batchOffsetResult
                                          + i * result.strides[result.Rank - 2]
                                          + j * result.strides[result.Rank - 1];

                        result.storage.Span[resultIndex] = sum;
                    }
                }
            }

            return result;
        }

        private int ComputeBatchOffset(int[] batchIndices, int[] batchShape, int[] strides)
        {
            int offset = 0;
            int rankDiff = strides.Length - batchShape.Length;
            for (int i = 0; i < batchShape.Length; i++)
            {
                int index = (batchShape[i] == 1) ? 0 : batchIndices[i];
                offset += index * strides[i + rankDiff];
            }
            return offset;
        }

        private int GetBatchOffset(int[] batchIndices, int[] strides)
        {
            int offset = this.offset;
            for (int i = 0; i < batchIndices.Length; i++)
            {
                offset += batchIndices[i] * strides[i];
            }
            return offset;
        }
    }
}
