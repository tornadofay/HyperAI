using System.Buffers;
using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    // Helper method to set a row in the tensor
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
     
        public void SetRow(int rowIndex, Tensor<T> rowTensor)
        {
            //EnsureNotDisposed();
            if (Rank < 2) throw new InvalidOperationException("SetRow requires at least a 2D tensor.");

            // Allow rowTensor to have the same rank if its first dimension is 1
            if (rowTensor.Rank == Rank && rowTensor.ShapeUnsafeRef[0] == 1)
            {
                rowTensor = rowTensor.Reshape(rowTensor.Shape.Skip(1).ToArray());
            }
            else if (rowTensor.Rank != Rank - 1)
            {
                throw new ArgumentException("Row tensor must have one less rank than the target tensor.", nameof(rowTensor));
            }

            if (!Shape.Skip(1).SequenceEqual(rowTensor.Shape))
                throw new ArgumentException("Row tensor shape does not match.", nameof(rowTensor));

            int rowSize = rowTensor.TotalSize;
            if (IsContiguous() && rowTensor.IsContiguous())
            {
                int destOffset = offset + rowIndex * strides[0];
                int sourceOffset = rowTensor.offset;
                rowTensor.storage.Span.Slice(sourceOffset, rowSize).CopyTo(storage.Span.Slice(destOffset, rowSize));
                return;
            }

            var idx = new int[shape.Length];
            var rowIdx = new int[rowTensor.shape.Length];
            for (int i = 0; i < rowSize; i++)
            {
                int rem = i;
                for (int d = rowTensor.shape.Length - 1; d >= 0; d--)
                {
                    rowIdx[d] = rem % rowTensor.shape[d];
                    rem /= rowTensor.shape[d];
                }
                idx[0] = rowIndex;
                for (int d = 0; d < rowTensor.shape.Length; d++) idx[d + 1] = rowIdx[d];
                this[idx] = rowTensor[rowIdx];
            }
        }

        public T[] ToArray()
        {
            //EnsureNotDisposed();
            T[] result = new T[totalSize];
            if (IsContiguous())
            {
                storage.Span.Slice(offset, totalSize).CopyTo(result);
                return result;
            }

            var idx = new int[shape.Length];
            int rank = shape.Length;
            int flat = offset;
            for (int i = 0; i < totalSize; i++)
            {
                result[i] = storage.Span[flat];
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
            return result;
        }

        /// <summary>
        /// Returns a read-only span over the tensor's logical contiguous storage.
        /// Throws when the tensor is not contiguous.
        /// </summary>
        public ReadOnlySpan<T> AsReadOnlySpan()
        {
            //EnsureNotDisposed();
            if (!IsContiguous())
                throw new InvalidOperationException("Tensor is not contiguous. Use ToArray() or CopyTo(...)." );
            return storage.Span.Slice(offset, totalSize);
        }

        /// <summary>
        /// Returns a writable span over the tensor's logical contiguous storage.
        /// Throws when the tensor is not contiguous.
        /// </summary>
        public Span<T> AsSpan()
        {
            //EnsureNotDisposed();
            if (!IsContiguous())
                throw new InvalidOperationException("Tensor is not contiguous. Use ToArray() or CopyTo(...)." );
            return storage.Span.Slice(offset, totalSize);
        }

        /// <summary>
        /// Returns read-only memory over the tensor's logical contiguous storage.
        /// Throws when the tensor is not contiguous.
        /// </summary>
        public ReadOnlyMemory<T> AsReadOnlyMemory()
        {
            //EnsureNotDisposed();
            if (!IsContiguous())
                throw new InvalidOperationException("Tensor is not contiguous. Use ToArray() or CopyTo(...)." );
            return storage.Memory.Slice(offset, totalSize);
        }



        public static Tensor<T> FromArray(T[] data, int[] shape)
        {
            if (data is null)
                throw new ArgumentNullException(nameof(data));
            if (shape is null)
                throw new ArgumentNullException(nameof(shape));
            if (shape.Length == 0)
                throw new ArgumentException("Shape cannot be empty.", nameof(shape));

            int totalSize = data.Length;
            int shapeTotalSize = shape.Aggregate(1, (a, b) => a * b);

            if (shapeTotalSize != totalSize)
            {
                throw new ArgumentException("Total size of the shape must match the length of the data array.", nameof(shape));
            }

            int[] strides = CalculateStrides(shape, isRowMajor: true);

            // Create a copy of the data to ensure data integrity
            T[] dataCopy = ArrayPool<T>.Shared.Rent(totalSize); // Use ArrayPool
            Array.Copy(data, dataCopy, totalSize);

            return FromRentedArray(dataCopy, shape, strides, totalSize, true, 0); // Use the correct constructor and set OwnsData = true;

        }


        public static Tensor<T> FromArray(T[] data)
        {
            if (data is null)
                throw new ArgumentNullException(nameof(data));

            int totalSize = data.Length; // Calculate total size once
            int[] shape = new[] { totalSize };  // Use int[]
            int[] strides = CalculateStrides(shape, isRowMajor: true);

            // Use ArrayPool for better memory management
            T[] dataCopy = ArrayPool<T>.Shared.Rent(totalSize);
            Array.Copy(data, dataCopy, totalSize);

            return FromRentedArray(dataCopy, shape, strides, totalSize, true, 0); // Use correct constructor and make it own the data
        }


        public static Tensor<T> FromArray(T[,] data)
        {
            if (data is null)
                throw new ArgumentNullException(nameof(data));

            int dim0 = data.GetLength(0);
            int dim1 = data.GetLength(1);
            int totalSize = dim0 * dim1;
            int[] shape = new[] { dim0, dim1 };  // int[]
            int[] strides = CalculateStrides(shape, isRowMajor: true);

            T[] dataCopy = ArrayPool<T>.Shared.Rent(totalSize);  // ArrayPool
            int index = 0;
            for (int i = 0; i < dim0; i++)
            {
                for (int j = 0; j < dim1; j++)
                {
                    dataCopy[index++] = data[i, j];
                }
            }

            return FromRentedArray(dataCopy, shape, strides, totalSize, true, 0); // Correct constructor, owns data
        }

        public static Tensor<T> FromArray(T[,,] data)
        {
            if (data is null)
                throw new ArgumentNullException(nameof(data));

            int dim0 = data.GetLength(0);
            int dim1 = data.GetLength(1);
            int dim2 = data.GetLength(2);
            int totalSize = dim0 * dim1 * dim2;
            int[] shape = new[] { dim0, dim1, dim2 }; // int[]
            int[] strides = CalculateStrides(shape, isRowMajor: true);

            T[] dataCopy = ArrayPool<T>.Shared.Rent(totalSize); // ArrayPool
            int index = 0;
            for (int i = 0; i < dim0; i++)
            {
                for (int j = 0; j < dim1; j++)
                {
                    for (int k = 0; k < dim2; k++)
                    {
                        dataCopy[index++] = data[i, j, k];
                    }
                }
            }

            return FromRentedArray(dataCopy, shape, strides, totalSize, true, 0); // Correct constructor, owns data
        }

        public string GetSampleData(int take_size = -1)
        {
            int final_size_taken = take_size <= 0 ? _trace_take_size : take_size;
            int count = Math.Min(final_size_taken, totalSize);
            if (IsContiguous())
                return string.Join(", ", storage.Array.Skip(offset).Take(count));

            var sample = new T[count];
            var idx = new int[shape.Length];
            int flat = offset;
            int rank = shape.Length;
            for (int i = 0; i < count; i++)
            {
                sample[i] = storage.Span[flat];
                if (i + 1 >= count) break;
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
            return string.Join(", ", sample);
        }

        public string GetShapeString()
        {
            return string.Join(", ", shape);
        }

        // Helper method to check if a tensor is contiguous
        internal bool IsContiguous(int[] strides, int[] shape)
        {
            int expectedStride = 1;
            for (int i = shape.Length - 1; i >= 0; i--)
            {
                if (strides[i] != expectedStride)
                    return false;
                expectedStride *= shape[i];
            }
            return true;
        }

        // Overload for the tensor itself
        internal bool IsContiguous()
        {
            return IsContiguous(strides, shape);
        }

        public bool HasNaN()
        {
            if (IsContiguous())
            {
                ReadOnlySpan<T> span = storage.Span;
                for (int i = 0; i < totalSize; i++)
                    if (T.IsNaN(span[offset + i])) return true;
                return false;
            }

            var idx = new int[shape.Length];
            int flat = offset;
            int rank = shape.Length;
            for (int i = 0; i < totalSize; i++)
            {
                if (T.IsNaN(storage.Span[flat])) return true;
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
            return false;
        }

        public bool HasInfinity()
        {
            if (IsContiguous())
            {
                ReadOnlySpan<T> span = storage.Span;
                for (int i = 0; i < totalSize; i++)
                    if (T.IsInfinity(span[offset + i])) return true;
                return false;
            }

            var idx = new int[shape.Length];
            int flat = offset;
            int rank = shape.Length;
            for (int i = 0; i < totalSize; i++)
            {
                if (T.IsInfinity(storage.Span[flat])) return true;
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
            return false;
        }

        public bool IsFinite()
        {
            if (IsContiguous())
            {
                ReadOnlySpan<T> span = storage.Span;
                for (int i = 0; i < totalSize; i++)
                    if (!T.IsFinite(span[offset + i])) return false;
                return true;
            }

            var idx = new int[shape.Length];
            int flat = offset;
            int rank = shape.Length;
            for (int i = 0; i < totalSize; i++)
            {
                if (!T.IsFinite(storage.Span[flat])) return false;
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
            return true;
        }

        public void Validate()
        {
            //EnsureNotDisposed();

            // Check that data array has sufficient length
            if (storage.Array.Length < offset + totalSize)
            {
                throw new InvalidOperationException("Data array is too small for the tensor's offset and total size.");
            }

            // Check that strides and shape have the same length
            if (strides.Length != shape.Length)
            {
                throw new InvalidOperationException("Strides and shape arrays must have the same length.");
            }

            // Check that totalSize matches the product of shape dimensions
            int computedTotalSize = shape.Aggregate(1, (a, b) => a * b);
            if (computedTotalSize != totalSize)
            {
                throw new InvalidOperationException("Total size does not match the product of shape dimensions.");
            }

            // Additional checks can be added here
        }

        private int NormalizeAxis(int axis)
        {
            if (shape.Length == 0)
                throw new InvalidOperationException("Tensor has no dimensions.");

            if (axis < 0)
                axis += shape.Length;

            if (axis < 0 || axis >= shape.Length)
                throw new ArgumentOutOfRangeException(nameof(axis), $"Axis {axis} is out of range for tensor with {shape.Length} dimensions.");

            return axis;
        }

        public Tensor<T> ClampMin(T minValue)
        {
            int totalSize = TotalSize;
            T[] result = ArrayPool<T>.Shared.Rent(totalSize); // Use ArrayPool

            if (totalSize >= ParallelizationThreshold && !T.IsNaN(minValue)) // NaN Check for proper parallelization
            {
                Parallel.For(0, totalSize, i =>
                {
                    result[i] = T.Max(storage.Span[offset + i], minValue);
                });
            }
            else
            {
                ReadOnlySpan<T> span = storage.Span;
                for (int i = 0; i < totalSize; i++)
                {
                    result[i] = T.Max(span[offset + i], minValue);
                }
            }

            int[] newShape = Shape; // Use the Shape property (returns a copy)
            int[] newStrides = CalculateStrides(newShape, isRowMajor); // Calculate strides based on shape and layout

            return FromRentedArray(result, newShape, newStrides, totalSize, isRowMajor, 0); // Correct constructor, owns data
        }

    }
}
