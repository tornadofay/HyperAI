using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public Tensor<T> Reshape(params int[] newShape)
        {
            //EnsureNotDisposed();

            int newTotalSize = 1;
            int unknownDimensionIndex = -1;

            for (int i = 0; i < newShape.Length; i++)
            {
                if (newShape[i] == -1)
                {
                    if (unknownDimensionIndex != -1)
                        throw new ArgumentException("Only one dimension can be set to -1.", nameof(newShape));
                    unknownDimensionIndex = i;
                }
                else if (newShape[i] <= 0)
                {
                    throw new ArgumentException("Each dimension size must be positive, except for -1.", nameof(newShape));
                }
                else
                {
                    newTotalSize *= newShape[i];
                }
            }

            if (unknownDimensionIndex != -1)
            {
                if (totalSize % newTotalSize != 0)
                    throw new ArgumentException("The total size of new dimensions must be divisible by the total size of the tensor.");

                newShape[unknownDimensionIndex] = totalSize / newTotalSize;
                newTotalSize *= newShape[unknownDimensionIndex];
            }
            else
            {
                if (newTotalSize != totalSize)
                    throw new ArgumentException("The total size of new dimensions must be the same as the total size of the tensor.");
            }

            // Reshaping a non-contiguous view with dense strides would corrupt logical layout.
            if (!IsContiguous())
            {
                var contiguous = CloneAsTensor();
                var newStrides = CalculateStrides(newShape, contiguous.isRowMajor);
                return contiguous.CreateSharedView(newShape, newStrides, totalSize, contiguous.offset);
            }

            var viewStrides = CalculateStrides(newShape, isRowMajor);
            return CreateSharedView(newShape, viewStrides, totalSize, offset);
        }

        public Tensor<T> Transpose(int axis1, int axis2)
        {
            //EnsureNotDisposed();

            int normalizedAxis1 = NormalizeAxis(axis1);
            int normalizedAxis2 = NormalizeAxis(axis2);

            if (axis1 < 0) axis1 += shape.Length;
            if (axis2 < 0) axis2 += shape.Length;

            if (axis1 < 0 || axis1 >= shape.Length)
                throw new ArgumentOutOfRangeException(nameof(axis1), "Axis1 is out of bounds.");

            if (axis2 < 0 || axis2 >= shape.Length)
                throw new ArgumentOutOfRangeException(nameof(axis2), "Axis2 is out of bounds.");

            int[] newShape = (int[])shape.Clone();
            int[] newStrides = (int[])strides.Clone();

            (newShape[axis1], newShape[axis2]) = (newShape[axis2], newShape[axis1]);
            (newStrides[axis1], newStrides[axis2]) = (newStrides[axis2], newStrides[axis1]);

            return CreateSharedView(newShape, newStrides, totalSize, offset);
            // return new Tensor<T>(data, newShape, newStrides);
        }


        public Tensor<T> ExpandDims(int axis)
        {
            //EnsureNotDisposed();
            int ndim = shape.Length;

            // Adjust negative axis
            if (axis < 0)
                axis += ndim + 1;

            if (axis < 0 || axis > ndim)
                throw new ArgumentOutOfRangeException(nameof(axis), "Axis is out of range.");

            int[] newShape = new int[ndim + 1];
            int[] newStrides = new int[ndim + 1];

            for (int i = 0; i < newShape.Length; i++)
            {
                if (i < axis)
                {
                    newShape[i] = shape[i];
                    newStrides[i] = strides.Length > 0 ? strides[i] : 1;
                }
                else if (i == axis)
                {
                    newShape[i] = 1;
                    // Size-1 dim: stride doesn't affect addressing. Use adjacent stride for safety.
                    newStrides[i] = (i < ndim && strides.Length > 0) ? strides[i] : 1;
                }
                else
                {
                    newShape[i] = shape[i - 1];
                    newStrides[i] = strides.Length > 0 ? strides[i - 1] : 1;
                }
            }

            return CreateSharedView(newShape, newStrides, totalSize, offset);
        }

        public Tensor<T> Squeeze(int? axis = null)
        {
            //EnsureNotDisposed();
            List<int> newShape = new List<int>(shape.Length);
            List<int> newStrides = new List<int>(shape.Length);
            int ndim = shape.Length;

            if (axis == null)
            {
                for (int i = 0; i < ndim; i++)
                {
                    if (shape[i] == 1) continue;
                    newShape.Add(shape[i]);
                    newStrides.Add(strides[i]);
                }
            }
            else
            {
                int ax = axis.Value;
                if (ax < 0) ax += ndim;
                if (ax < 0 || ax >= ndim)
                    throw new ArgumentOutOfRangeException(nameof(axis), "Axis is out of range.");
                if (shape[ax] != 1)
                    throw new InvalidOperationException($"Cannot squeeze dimension at axis {axis} with size {shape[ax]}.");

                for (int i = 0; i < ndim; i++)
                {
                    if (i == ax) continue;
                    newShape.Add(shape[i]);
                    newStrides.Add(strides[i]);
                }
            }

            int newTotalSize = newShape.Count == 0 ? 1 : newShape.Aggregate(1, (a, b) => a * b);
            return CreateSharedView(newShape.ToArray(), newStrides.ToArray(), newTotalSize, offset);
        }

        public Tensor<T> Permute(params int[] axes)
        {
            //EnsureNotDisposed();

            if (axes.Length != shape.Length)
                throw new ArgumentException("The number of axes must equal the tensor's number of dimensions.", nameof(axes));

            int ndim = shape.Length;
            bool[] axisSeen = new bool[ndim];

            int[] newShape = new int[ndim];
            int[] newStrides = new int[ndim];

            for (int i = 0; i < ndim; i++)
            {
                int axis = axes[i];
                if (axis < 0)
                    axis += ndim;

                if (axis < 0 || axis >= ndim)
                    throw new ArgumentOutOfRangeException(nameof(axes), $"Axis {axis} is out of range.");

                if (axisSeen[axis])
                    throw new ArgumentException($"Axis {axis} is repeated in permutation.", nameof(axes));

                axisSeen[axis] = true;

                newShape[i] = shape[axis];
                newStrides[i] = strides[axis];
            }

            return CreateSharedView(newShape, newStrides, totalSize, offset);
            // return new Tensor<T>(data, newShape, newStrides);
        }

        public Tensor<T> Flatten()
        {
            //EnsureNotDisposed();
            var source = IsContiguous() ? this : CloneAsTensor();
            int[] newShape = new int[] { totalSize };
            var newStrides = new int[] { 1 }; // Stride for 1D tensor is 1
            return source.CreateSharedView(newShape, newStrides, totalSize, source.offset);
        }
    }
}

