using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public (Tensor<T> Q, Tensor<T> R) QRDecomposition()
        {
            //EnsureNotDisposed();
            if (Rank != 2)
                throw new InvalidOperationException("QR Decomposition requires a 2D tensor.");

            int m = shape[0];
            int n = shape[1];
            var Q = new Tensor<T>(m, n);
            var R = new Tensor<T>(n, n);

            var AColumns = new Tensor<T>[n];
            for (int k = 0; k < n; k++)
            {
                AColumns[k] = GetColumn(k);
            }

            var QColumns = new Tensor<T>[n];

            for (int k = 0; k < n; k++)
            {
                var v = AColumns[k].Copy();

                for (int j = 0; j < k; j++)
                {
                    R[j, k] = QColumns[j].DotProduct(AColumns[k]);
                    v.SubtractInPlace(QColumns[j].MultiplyScalar(R[j, k]));
                }

                R[k, k] = v.Norm();
                QColumns[k] = v.DivideScalar(R[k, k]);

                // Set Q column
                Q.SetColumn(k, QColumns[k]);
            }

            return (Q, R);
        }

        // Helper method to get a column as a vector
        private Tensor<T> GetColumn(int columnIndex)
        {
            var column = new Tensor<T>(shape[0]);
            for (int i = 0; i < shape[0]; i++)
            {
                column[i] = this[i, columnIndex];
            }
            return column;
        }

        // Helper method to set a column from a vector
        private void SetColumn(int columnIndex, Tensor<T> column)
        {
            for (int i = 0; i < shape[0]; i++)
            {
                this[i, columnIndex] = column[i];
            }
        }

        // Helper method to compute dot product
        private T DotProduct(Tensor<T> other)
        {
            //EnsureNotDisposed();
            if (totalSize != other.totalSize)
                throw new InvalidOperationException("Vectors must be the same size for dot product.");

            ReadOnlySpan<T> left = storage.Span;
            ReadOnlySpan<T> right = other.storage.Span;
            T sum = T.Zero;
            for (int i = 0; i < totalSize; i++)
            {
                sum += left[offset + i] * right[other.offset + i];
            }
            return sum;
        }

        // Helper method to compute the Euclidean norm
        private T Norm()
        {
            //EnsureNotDisposed();
            ReadOnlySpan<T> span = storage.Span;
            T sum = T.Zero;
            for (int i = 0; i < totalSize; i++)
            {
                T v = span[offset + i];
                sum += v * v;
            }
            return T.Sqrt(sum);
        }

    }
}
