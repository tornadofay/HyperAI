using System.Buffers;
using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {

        public Tensor<T> Repeat(int repeats, int axis)
        {
            //EnsureNotDisposed();

            if (repeats <= 0)
                throw new ArgumentException("Repeats must be a positive integer.", nameof(repeats));

            int ndim = shape.Length;

            // Adjust negative axis
            if (axis < 0)
                axis += ndim;

            if (axis < 0 || axis >= ndim)
                throw new ArgumentOutOfRangeException(nameof(axis), "Axis is out of range.");

            int[] newShape = (int[])shape.Clone();
            newShape[axis] *= repeats;

            int newTotalSize = totalSize * repeats;
            T[] newData = ArrayPool<T>.Shared.Rent(newTotalSize);

            int[] originalStrides = CalculateStrides(shape, isRowMajor);
            int[] newStrides = CalculateStrides(newShape, isRowMajor);

            int repeatSize = shape[axis];
            int blockSize = originalStrides[axis];
            int outerSize = totalSize / (repeatSize * blockSize);

            if (newTotalSize >= ParallelizationThreshold)
            {
                Parallel.For(0, outerSize, outerIndex =>
                {
                    int sourceOffset = outerIndex * repeatSize * blockSize;
                    int destOffsetBase = outerIndex * repeats * repeatSize * blockSize;

                    for (int r = 0; r < repeats; r++)
                    {
                        int destOffset = destOffsetBase + r * repeatSize * blockSize;
                        Array.Copy(storage.Array, sourceOffset, newData, destOffset, repeatSize * blockSize);
                    }
                });
            }
            else
            {
                for (int outerIndex = 0; outerIndex < outerSize; outerIndex++)
                {
                    int sourceOffset = outerIndex * repeatSize * blockSize;
                    int destOffsetBase = outerIndex * repeats * repeatSize * blockSize;

                    for (int r = 0; r < repeats; r++)
                    {
                        int destOffset = destOffsetBase + r * repeatSize * blockSize;
                        Array.Copy(storage.Array, sourceOffset, newData, destOffset, repeatSize * blockSize);
                    }
                }
            }

            // Note: Return newData to the pool when appropriate (handled in Dispose of Tensor)

            return FromRentedArray(newData, newShape, newStrides, newTotalSize, isRowMajor);
        }

        public Tensor<T> Copy()
        {
            return CloneAsTensor();
        }

        public object Clone()
        {
            return CloneAsTensor();
        }

        public Tensor<T> CloneAsTensor()
        {
            T[] newData = ToArray(); // layout-safe logical copy
            return new Tensor<T>(newData, (int[])shape.Clone());
        }

        public bool Equals(Tensor<T>? other)
        {
            if (other == null)
                return false;
            if (ReferenceEquals(this, other))
                return true;
            if (!shape.SequenceEqual(other.shape))
                return false;

            if (IsContiguous() && other.IsContiguous())
            {
                ReadOnlySpan<T> left = storage.Span;
                ReadOnlySpan<T> right = other.storage.Span;
                for (int i = 0; i < totalSize; i++)
                {
                    if (!left[offset + i].Equals(right[other.offset + i]))
                        return false;
                }
                return true;
            }

            // Strided fallback: compare in logical row-major order without per-element index arrays.
            var idxA = new int[shape.Length];
            var idxB = new int[shape.Length];
            int flatA = offset;
            int flatB = other.offset;
            int rank = shape.Length;
            for (int i = 0; i < totalSize; i++)
            {
                if (!storage.Span[flatA].Equals(other.storage.Span[flatB])) return false;
                if (i + 1 >= totalSize) break;
                for (int d = rank - 1; d >= 0; d--) { if (shape[d] <= 1) continue; idxA[d]++; if (idxA[d] < shape[d]) { flatA += strides[d]; break; } flatA -= (shape[d] - 1) * strides[d]; idxA[d] = 0; }
                for (int d = rank - 1; d >= 0; d--) { if (other.shape[d] <= 1) continue; idxB[d]++; if (idxB[d] < other.shape[d]) { flatB += other.strides[d]; break; } flatB -= (other.shape[d] - 1) * other.strides[d]; idxB[d] = 0; }
            }
            return true;
        }

        public override int GetHashCode()
        {
            var hc = new HashCode();
            for (int i = 0; i < shape.Length; i++) hc.Add(shape[i]);
            if (IsContiguous())
            {
                for (int i = 0; i < totalSize; i++) hc.Add(storage.Span[offset + i]);
            }
            else
            {
                var idx = new int[shape.Length]; int flat = offset; int rank = shape.Length;
                for (int i = 0; i < totalSize; i++)
                {
                    hc.Add(storage.Span[flat]);
                    if (i + 1 >= totalSize) break;
                    for (int d = rank - 1; d >= 0; d--) { if (shape[d] <= 1) continue; idx[d]++; if (idx[d] < shape[d]) { flat += strides[d]; break; } flat -= (shape[d] - 1) * strides[d]; idx[d] = 0; }
                }
            }
            hc.Add(totalSize);
            return hc.ToHashCode();
        }
    }
}


