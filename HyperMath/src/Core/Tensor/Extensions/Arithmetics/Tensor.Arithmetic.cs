using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    public enum BackendType
    {
        CPU,
        GPU
    }
    public enum PaddingType
    {
        Valid,
        Same
    }

    public enum OperationType
    {
        Add,
        Subtract,
        Multiply,
        Divide,
        Negate,
        Other,
        Identity,
        // Add more operations as needed
    }

    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public Tensor<T> Exp()
        {
            return ScalarOperation(x => T.Exp(x), OperationType.Other);
        }

        public Tensor<T> Negate()
        {
            return ScalarOperation((x) => -x, OperationType.Negate);
        }

        public Tensor<T> Reciprocal()
        {
            return ScalarOperation((x) => T.One / x, OperationType.Other);
        }

        public Tensor<T> Log()
        {
            return ScalarOperation(x => T.Log(x), OperationType.Other);
        }

        public Tensor<T> OneSubtract()
        {
            //EnsureNotDisposed();
            return ScalarOperation(x => T.One - x, OperationType.Other);
        }

        /// <summary>
        /// Computes the square root of each element in the tensor.
        /// </summary>
        public Tensor<T> Sqrt()
        {
            var result = new Tensor<T>(this.Shape);
            Span<T> dst = result.storage.Span;
            ReadOnlySpan<T> src = storage.Span;
            for (int i = 0; i < this.TotalSize; i++)
            {
                dst[i] = T.Sqrt(src[offset + i]);
            }
            return result;
        }

        /// <summary>
        /// Raises each element in the tensor to the specified power.
        /// </summary>
        /// <param name="power">The power to raise each element to.</param>
        /// <returns>A new tensor with each element raised to the given power.</returns>
        public Tensor<T> Pow(T power)
        {
            var result = new Tensor<T>(this.Shape);
            Span<T> dst = result.storage.Span;
            ReadOnlySpan<T> src = storage.Span;
            for (int i = 0; i < this.TotalSize; i++)
            {
                dst[i] = T.Pow(src[offset + i], power);
            }
            return result;
        }

        /// <summary>
        /// Calculates the variance along the specified axis, given the mean.
        /// </summary>
        /// <param name="axis">The axis along which to calculate variance.</param>
        /// <param name="mean">The precomputed mean along the specified axis.</param>
        /// <returns>A tensor representing the variance.</returns>
        public Tensor<T> Variance(int axis, Tensor<T> mean)
        {
            // Assuming axis 0 for batch statistics (e.g., batch size as axis 0)
            if (axis != 0)
                throw new NotImplementedException("Only axis 0 is supported for variance computation.");

            var variance = new Tensor<T>(new int[] { 1, this.ShapeUnsafeRef[1] });
            int batchSize = this.ShapeUnsafeRef[0];
            int cols = this.ShapeUnsafeRef[1];
            Span<T> dst = variance.storage.Span;
            ReadOnlySpan<T> src = storage.Span;
            ReadOnlySpan<T> meanSpan = mean.storage.Span;

            for (int i = 0; i < cols; i++)
            {
                T sum = T.Zero;
                for (int j = 0; j < batchSize; j++)
                {
                    T diff = src[offset + j * strides[0] + i * strides[1]] - meanSpan[mean.offset + i * (mean.strides.Length > 1 ? mean.strides[1] : 1)];
                    sum += diff * diff;
                }
                dst[i] = sum / T.CreateChecked(batchSize);
            }

            return variance;
        }
    }
}
