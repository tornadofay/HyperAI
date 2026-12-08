using System.Buffers;
using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private Tensor<T> Reduce(int axis, Func<T, T, T> reduction, T initial)
        {
            axis = NormalizeAxis(axis);
            if (axis < 0 || axis >= shape.Length) throw new ArgumentOutOfRangeException(nameof(axis));

            int[] newShape = new int[shape.Length - 1];
            int[] srcDimForResultDim = new int[newShape.Length];
            for (int i = 0, j = 0; i < shape.Length; i++)
            {
                if (i == axis) continue;
                newShape[j] = shape[i];
                srcDimForResultDim[j] = i;
                j++;
            }
            int[] newStrides = CalculateStrides(newShape, isRowMajor);
            int newTotalSize = newShape.Length > 0 ? newShape.Aggregate(1, (a, b) => a * b) : 1;
            T[] resultData = ArrayPool<T>.Shared.Rent(newTotalSize);

            ReduceAxisCore(resultData, newShape, srcDimForResultDim, axis, initial, reduction, hasInitial: true);
            return FromRentedArray(resultData, newShape, newStrides, newTotalSize, isRowMajor);
        }

        private Tensor<T> Reduce(int axis, Func<T, T, T> reduction, bool keepDims = false)
        {
            axis = NormalizeAxis(axis);
            int ndim = shape.Length;
            if (ndim == 0)
                throw new InvalidOperationException("Cannot perform reduction on a scalar tensor.");
            if (axis < 0 || axis >= ndim)
                throw new ArgumentOutOfRangeException(nameof(axis), $"Axis {axis} is out of range for tensor of rank {ndim}.");

            int[] resultShape;
            int[] reducedShape;
            int[] srcDimForResultDim;
            if (keepDims)
            {
                resultShape = (int[])shape.Clone();
                resultShape[axis] = 1;
                reducedShape = resultShape;
                srcDimForResultDim = new int[ndim];
                for (int i = 0; i < ndim; i++) srcDimForResultDim[i] = i;
            }
            else
            {
                resultShape = new int[ndim - 1];
                srcDimForResultDim = new int[ndim - 1];
                for (int i = 0, j = 0; i < ndim; i++)
                {
                    if (i == axis) continue;
                    resultShape[j] = shape[i];
                    srcDimForResultDim[j] = i;
                    j++;
                }
                reducedShape = resultShape;
            }

            int[] resultStrides = CalculateStrides(resultShape, isRowMajor);
            int resultTotalSize = resultShape.Length > 0 ? resultShape.Aggregate(1, (a, b) => a * b) : 1;
            T[] resultData = ArrayPool<T>.Shared.Rent(resultTotalSize);

            // Use result-shape odometer; when keepDims the axis dim is 1 so it naturally contributes 0.
            ReduceAxisCore(resultData, reducedShape, srcDimForResultDim, axis, default!, reduction, hasInitial: false);
            return FromRentedArray(resultData, resultShape, resultStrides, resultTotalSize, isRowMajor);
        }

        private void ReduceAxisCore(T[] resultData, int[] resultShape, int[] srcDimForResultDim, int axis, T initial, Func<T, T, T> reduction, bool hasInitial)
        {
            int resultSize = resultShape.Length > 0 ? 1 : 1;
            for (int i = 0; i < resultShape.Length; i++) resultSize *= resultShape[i];
            int axisLen = shape[axis];
            int axisStride = strides[axis];
            T[] srcArr = storage.Array;
            int srcOffset = offset;

            void ReduceRange(int start, int end)
            {
                // Decode starting logical coordinate for 'start' then walk with odometer.
                var coord = new int[resultShape.Length];
                int rem = start;
                for (int d = resultShape.Length - 1; d >= 0; d--)
                {
                    int dim = resultShape[d];
                    coord[d] = dim == 0 ? 0 : rem % dim;
                    rem = dim == 0 ? 0 : rem / dim;
                }
                int srcBase = srcOffset;
                for (int d = 0; d < resultShape.Length; d++)
                    srcBase += coord[d] * strides[srcDimForResultDim[d]];

                for (int r = start; r < end; r++)
                {
                    T acc = hasInitial ? initial : srcArr[srcBase];
                    int s = hasInitial ? srcBase : srcBase + axisStride;
                    int startK = hasInitial ? 0 : 1;
                    for (int k = startK; k < axisLen; k++)
                    {
                        acc = reduction(acc, srcArr[s]);
                        s += axisStride;
                    }
                    resultData[r] = acc;

                    if (r + 1 >= end) break;
                    for (int d = resultShape.Length - 1; d >= 0; d--)
                    {
                        if (resultShape[d] <= 0) continue;
                        coord[d]++;
                        if (coord[d] < resultShape[d]) { srcBase += strides[srcDimForResultDim[d]]; break; }
                        srcBase -= (resultShape[d] - 1) * strides[srcDimForResultDim[d]];
                        coord[d] = 0;
                    }
                }
            }

            long work = (long)resultSize * axisLen;
            if (work >= ParallelizationThreshold && resultSize > 1)
            {
                int workers = Math.Min(Environment.ProcessorCount, resultSize);
                int chunk = (resultSize + workers - 1) / workers;
                Parallel.For(0, workers, w =>
                {
                    int start = w * chunk;
                    int end = Math.Min(resultSize, start + chunk);
                    if (start < end) ReduceRange(start, end);
                });
            }
            else
            {
                ReduceRange(0, resultSize);
            }
        }

        #region Reduction Operations

        public T Sum()
        {
            if (totalSize == 0)
                return T.Zero;

            if (IsContiguous())
            {
                T[] arr = storage.Array;
                int start = offset;
                if (totalSize >= ParallelizationThreshold)
                {
                    T sum = T.Zero;
                    object lockObj = new object();
                    Parallel.For(0, totalSize, () => T.Zero, (i, state, localSum) =>
                    {
                        localSum += arr[start + i];
                        return localSum;
                    },
                    localSum => { lock (lockObj) { sum += localSum; } });
                    return sum;
                }
                T s = T.Zero;
                for (int i = 0; i < totalSize; i++) s += arr[start + i];
                return s;
            }

            T total = T.Zero;
            var idx = new int[shape.Length];
            int flat = offset;
            int rank = shape.Length;
            for (int i = 0; i < totalSize; i++)
            {
                total += storage.Span[flat];
                if (i + 1 >= totalSize) break;
                if (isRowMajor)
                {
                    for (int d = rank - 1; d >= 0; d--)
                    {
                        if (shape[d] <= 1) continue;
                        idx[d]++;
                        if (idx[d] < shape[d]) { flat += strides[d]; break; }
                        flat -= (shape[d] - 1) * strides[d];
                        idx[d] = 0;
                    }
                }
                else
                {
                    for (int d = 0; d < rank; d++)
                    {
                        if (shape[d] <= 1) continue;
                        idx[d]++;
                        if (idx[d] < shape[d]) { flat += strides[d]; break; }
                        flat -= (shape[d] - 1) * strides[d];
                        idx[d] = 0;
                    }
                }
            }
            return total;
        }

        public Tensor<T> Sum(int axis, bool keepDims = false)
        {
            axis = NormalizeAxis(axis);
            return Reduce(axis, (a, b) => a + b, keepDims);
        }

        public T Mean()
        {
            //EnsureNotDisposed();
            if (totalSize == 0) return T.Zero;
            T sum = Sum();
            return sum / T.CreateChecked(totalSize);
        }

        public T Max()
        {
            //EnsureNotDisposed();
            if (totalSize == 0)
                throw new InvalidOperationException("Cannot compute Max of an empty tensor.");

            if (IsContiguous())
            {
                var span = storage.Span;
                int start = offset;
                T max = span[start];
                for (int i = 1; i < totalSize; i++)
                {
                    T v = span[start + i];
                    if (v > max) max = v;
                }
                return max;
            }

            // Strided fallback
            var idx = new int[shape.Length];
            int flat = offset;
            int rank = shape.Length;
            T maxNC = storage.Span[flat];
            for (int i = 1; i < totalSize; i++)
            {
                if (isRowMajor) { for (int d = rank - 1; d >= 0; d--) { if (shape[d] <= 1) continue; idx[d]++; if (idx[d] < shape[d]) { flat += strides[d]; break; } flat -= (shape[d] - 1) * strides[d]; idx[d] = 0; } }
                else { for (int d = 0; d < rank; d++) { if (shape[d] <= 1) continue; idx[d]++; if (idx[d] < shape[d]) { flat += strides[d]; break; } flat -= (shape[d] - 1) * strides[d]; idx[d] = 0; } }
                T v = storage.Span[flat];
                if (v > maxNC) maxNC = v;
            }
            return maxNC;
        }

        public T Min()
        {
            //EnsureNotDisposed();
            if (totalSize == 0)
                throw new InvalidOperationException("Cannot compute Min of an empty tensor.");

            if (IsContiguous())
            {
                var span = storage.Span;
                int start = offset;
                T min = span[start];
                for (int i = 1; i < totalSize; i++)
                {
                    T v = span[start + i];
                    if (v < min) min = v;
                }
                return min;
            }

            // Strided fallback
            var idx = new int[shape.Length];
            int flat = offset;
            int rank = shape.Length;
            T minNC = storage.Span[flat];
            for (int i = 1; i < totalSize; i++)
            {
                if (isRowMajor) { for (int d = rank - 1; d >= 0; d--) { if (shape[d] <= 1) continue; idx[d]++; if (idx[d] < shape[d]) { flat += strides[d]; break; } flat -= (shape[d] - 1) * strides[d]; idx[d] = 0; } }
                else { for (int d = 0; d < rank; d++) { if (shape[d] <= 1) continue; idx[d]++; if (idx[d] < shape[d]) { flat += strides[d]; break; } flat -= (shape[d] - 1) * strides[d]; idx[d] = 0; } }
                T v = storage.Span[flat];
                if (v < minNC) minNC = v;
            }
            return minNC;
        }

        public Tensor<T> Mean(int axis, bool keepDims = false)
        {
            axis = NormalizeAxis(axis);
            var sumTensor = Sum(axis, keepDims);
            int reduceDim = shape[axis];
            T divisor = T.CreateChecked(reduceDim);
            return sumTensor.DivideScalar(divisor);
        }

        public Tensor<T> Max(int axis, bool keepDims = false)
        {
            axis = NormalizeAxis(axis);
            return Reduce(axis, (a, b) => a.CompareTo(b) > 0 ? a : b, keepDims);
        }

        public Tensor<T> Min(int axis, bool keepDims = false)
        {
            axis = NormalizeAxis(axis);
            return Reduce(axis, (a, b) => a.CompareTo(b) < 0 ? a : b, keepDims);
        }

        public Tensor<T> Slice(int start, int length)
        {
            var slices = new (int? Start, int? End, int? Step)[shape.Length];
            slices[0] = (start, start + length, null);
            for (int i = 1; i < shape.Length; i++)
            {
                slices[i] = (null, null, null);
            }
            return Slice(slices);
        }

        public Tensor<T> Slice(params (int? Start, int? End, int? Step)[] slices)
        {
            //EnsureNotDisposed();
            int rank = shape.Length;
            if (slices.Length != rank)
                throw new ArgumentException($"Number of slices ({slices.Length}) must match tensor rank ({rank}).");

            int[] newShape = new int[rank];
            int[] newStrides = new int[rank];
            int newTotalSize = 1;
            int newOffset = offset;

            for (int i = 0; i < rank; i++)
            {
                int dimSize = shape[i];
                int stride = strides[i];
                var (start, end, step) = slices[i];
                int s = step ?? 1;
                if (s == 0)
                    throw new ArgumentException("Slice step cannot be zero.", nameof(slices));

                int begin = start.HasValue ? start.Value >= 0 ? start.Value : dimSize + start.Value : s > 0 ? 0 : dimSize - 1;
                int stop = end.HasValue ? end.Value >= 0 ? end.Value : dimSize + end.Value : s > 0 ? dimSize : -1;

                if (s > 0)
                {
                    begin = Math.Max(begin, 0);
                    stop = Math.Min(stop, dimSize);
                }
                else
                {
                    begin = Math.Min(begin, dimSize - 1);
                    stop = Math.Max(stop, -1);
                }

                if (s > 0 && begin >= stop || s < 0 && begin <= stop)
                {
                    newShape[i] = 0;
                    newStrides[i] = stride * s;
                    continue;
                }

                int count = (int)Math.Ceiling((double)(stop - begin) / s);
                newShape[i] = count;
                newStrides[i] = stride * s;
                newOffset += begin * stride; // Update offset based on slicing
                newTotalSize *= count;
            }

            // Create new Tensor sharing the same data array with updated shape, strides, totalSize, and offset
            return CreateView(
                shape: newShape,
                strides: newStrides,
                totalSize: newTotalSize,
                offset: newOffset
            );
        }

        public void ClipInPlace(T minValue, T maxValue)
        {
            //EnsureNotDisposed();
            if (IsContiguous())
            {
                var span = storage.Span;
                int start = offset;
                for (int i = 0; i < totalSize; i++)
                {
                    var index = start + i;
                    T v = span[index];
                    if (T.IsNaN(v) || T.IsInfinity(v))
                        span[index] = T.Zero;
                    else if (v.CompareTo(minValue) < 0)
                        span[index] = minValue;
                    else if (v.CompareTo(maxValue) > 0)
                        span[index] = maxValue;
                }
                return;
            }

                        var idx = new int[shape.Length];
            int flat = offset;
            int rank = shape.Length;
            for (int i = 0; i < totalSize; i++)
            {
                T v = storage.Span[flat];
                if (T.IsNaN(v) || T.IsInfinity(v)) storage.Span[flat] = T.Zero;
                else if (v.CompareTo(minValue) < 0) storage.Span[flat] = minValue;
                else if (v.CompareTo(maxValue) > 0) storage.Span[flat] = maxValue;

                if (i + 1 >= totalSize) break;
                if (isRowMajor)
                {
                    for (int d = rank - 1; d >= 0; d--) { if (shape[d] <= 1) continue; idx[d]++; if (idx[d] < shape[d]) { flat += strides[d]; break; } flat -= (shape[d] - 1) * strides[d]; idx[d] = 0; }
                }
                else
                {
                    for (int d = 0; d < rank; d++) { if (shape[d] <= 1) continue; idx[d]++; if (idx[d] < shape[d]) { flat += strides[d]; break; } flat -= (shape[d] - 1) * strides[d]; idx[d] = 0; }
                }
            }
        }


        public Tensor<T> Gather(int[] indices)
        {
            //EnsureNotDisposed();

            if (Rank == 0)
                throw new InvalidOperationException("Cannot gather from a scalar tensor.");

            if (indices == null)
                throw new ArgumentNullException(nameof(indices), "Indices array cannot be null.");

            // Validate all indices
            for (int i = 0; i < indices.Length; i++)
            {
                if (indices[i] < 0 || indices[i] >= shape[0])
                    throw new ArgumentOutOfRangeException(nameof(indices), $"Index {indices[i]} is out of bounds for axis 0 with size {shape[0]}.");
            }

            // Determine new shape by replacing axis 0 with the length of indices
            int[] newShape = (int[])shape.Clone();
            newShape[0] = indices.Length;

            int[] newStrides = CalculateStrides(newShape, isRowMajor);
            int[] indexableShape = newShape; // Assuming axis 0 is being indexed

            // Create the result tensor
            Tensor<T> result = new Tensor<T>(newShape);
            int blockSize = 1;
            for (int d = 1; d < shape.Length; d++) blockSize *= shape[d];

            if (IsContiguous())
            {
                for (int i = 0; i < indices.Length; i++)
                {
                    int index = indices[i];
                    int srcIndex = offset + index * blockSize;
                    int destIndex = result.offset + i * blockSize;
                    Array.Copy(storage.Array, srcIndex, result.storage.Array, destIndex, blockSize);
                }
                return result;
            }

            for (int i = 0; i < indices.Length; i++)
            {
                int index = indices[i];
                int srcBase = offset + index * strides[0];
                int dstBase = result.offset + i * result.strides[0];
                for (int j = 0; j < blockSize; j++)
                {
                    // For non-contiguous inner layout, walk by logical block element.
                    int rem = j;
                    int srcOff = srcBase;
                    int dstOff = dstBase;
                    for (int d = shape.Length - 1; d >= 1; d--)
                    {
                        int dim = shape[d];
                        int idx = rem % dim;
                        rem /= dim;
                        srcOff += idx * strides[d];
                        dstOff += idx * result.strides[d];
                    }
                    result.storage.Array[dstOff] = storage.Array[srcOff];
                }
            }

            return result;
        }


        //public Tensor<T> Gather(int[] indices)
        //{
        //    EnsureNotDisposed();
        //    if (Rank == 0) throw new InvalidOperationException("Cannot gather from a scalar tensor.");

        //    int[] newShape = (int[])shape.Clone();
        //    newShape[0] = indices.Length;
        //    var newStrides = CalculateStrides(newShape, isRowMajor);
        //    Tensor<T> result = new Tensor<T>(newShape);

        //    int copyLength = strides[0];
        //    for (int i = 0; i < indices.Length; i++)
        //    {
        //        int srcIndex = offset + indices[i] * strides[0];
        //        int destIndex = i * result.strides[0];

        //        Array.Copy(data, srcIndex, result.data, destIndex, copyLength);
        //    }

        //    return result;
        //}

        public Tensor<T> Clip(T minValue, T maxValue)
        {
            //EnsureNotDisposed();
            var result = new Tensor<T>((int[])shape.Clone());
            var dst = result.storage.Span;

            if (IsContiguous())
            {
                var src = storage.Span;
                int start = offset;
                for (int i = 0; i < totalSize; i++)
                {
                    T v = src[start + i];
                    if (T.IsNaN(v) || T.IsInfinity(v)) dst[i] = T.Zero;
                    else if (v.CompareTo(minValue) < 0) dst[i] = minValue;
                    else if (v.CompareTo(maxValue) > 0) dst[i] = maxValue;
                    else dst[i] = v;
                }
                return result;
            }

            var idx = new int[shape.Length];
            int flat = offset;
            int rank = shape.Length;
            for (int i = 0; i < totalSize; i++)
            {
                T v = storage.Span[flat];
                if (T.IsNaN(v) || T.IsInfinity(v)) dst[i] = T.Zero;
                else if (v.CompareTo(minValue) < 0) dst[i] = minValue;
                else if (v.CompareTo(maxValue) > 0) dst[i] = maxValue;
                else dst[i] = v;

                if (i + 1 >= totalSize) break;
                if (isRowMajor)
                {
                    for (int d = rank - 1; d >= 0; d--) { if (shape[d] <= 1) continue; idx[d]++; if (idx[d] < shape[d]) { flat += strides[d]; break; } flat -= (shape[d] - 1) * strides[d]; idx[d] = 0; }
                }
                else
                {
                    for (int d = 0; d < rank; d++) { if (shape[d] <= 1) continue; idx[d]++; if (idx[d] < shape[d]) { flat += strides[d]; break; } flat -= (shape[d] - 1) * strides[d]; idx[d] = 0; }
                }
            }
            return result;
        }

        #endregion

        public Tensor<T> Clamp(T min, T max)
        {
            //EnsureNotDisposed();
            if (min.CompareTo(max) > 0)
                throw new ArgumentException("The minimum value cannot be greater than the maximum value.");

            var result = new Tensor<T>((int[])shape.Clone());
            var dst = result.storage.Span;

            if (IsContiguous())
            {
                var src = storage.Span;
                int start = offset;
                for (int i = 0; i < totalSize; i++)
                {
                    T value = src[start + i];
                    if (value.CompareTo(min) < 0) dst[i] = min;
                    else if (value.CompareTo(max) > 0) dst[i] = max;
                    else dst[i] = value;
                }
                return result;
            }

            var idx = new int[shape.Length];
            int flat = offset;
            int rank = shape.Length;
            for (int i = 0; i < totalSize; i++)
            {
                T value = storage.Span[flat];
                if (value.CompareTo(min) < 0) dst[i] = min;
                else if (value.CompareTo(max) > 0) dst[i] = max;
                else dst[i] = value;

                if (i + 1 >= totalSize) break;
                if (isRowMajor)
                {
                    for (int d = rank - 1; d >= 0; d--) { if (shape[d] <= 1) continue; idx[d]++; if (idx[d] < shape[d]) { flat += strides[d]; break; } flat -= (shape[d] - 1) * strides[d]; idx[d] = 0; }
                }
                else
                {
                    for (int d = 0; d < rank; d++) { if (shape[d] <= 1) continue; idx[d]++; if (idx[d] < shape[d]) { flat += strides[d]; break; } flat -= (shape[d] - 1) * strides[d]; idx[d] = 0; }
                }
            }
            return result;
        }
    }
}









