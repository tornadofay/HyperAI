using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public Tensor<T> MatMulStrassen(Tensor<T> other)
        {
            //EnsureNotDisposed();
           // other.EnsureNotDisposed();

            if (Rank != 2 || other.Rank != 2)
                throw new InvalidOperationException("MatMulStrassen requires both tensors to be 2D.");

            int m = shape[0];
            int n = shape[1];
            int p = other.shape[1];

            if (n != other.shape[0])
                throw new InvalidOperationException("Inner dimensions must match for MatMulStrassen.");

            // Determine the next power of two
            int maxSize = Math.Max(Math.Max(m, n), p);
            int newSize = NextPowerOfTwo(maxSize);

            // Pad matrices to newSize x newSize
            Tensor<T> A = PadMatrix(this, newSize, newSize);
            Tensor<T> B = PadMatrix(other, newSize, newSize);

            // Perform Strassen multiplication
            Tensor<T> C = A.StrassenMultiply(B);

            // Extract the result without padding
            Tensor<T> result = C.Slice((Start: 0, End: m, Step: null), (Start: 0, End: p, Step: null));

            return result;
        }

        private int NextPowerOfTwo(int n)
        {
            int p = 1;
            while (p < n)
                p <<= 1;
            return p;
        }

        private Tensor<T> PadMatrix(Tensor<T> matrix, int rows, int cols)
        {
            var padded = new Tensor<T>(rows, cols);
            int originalRows = matrix.shape[0];
            int originalCols = matrix.shape[1];

            // Fast path: contiguous rows
            if (matrix.strides.Length == 2 && matrix.strides[1] == 1 && padded.strides[1] == 1)
            {
                for (int i = 0; i < originalRows; i++)
                {
                    Array.Copy(
                        sourceArray: matrix.storage.Array,
                        sourceIndex: matrix.offset + i * matrix.strides[0],
                        destinationArray: padded.storage.Array,
                        destinationIndex: padded.offset + i * padded.strides[0],
                        length: originalCols
                    );
                }
                return padded;
            }

            for (int i = 0; i < originalRows; i++)
            {
                for (int j = 0; j < originalCols; j++)
                {
                    padded.storage.Array[padded.offset + i * padded.strides[0] + j * padded.strides[1]] =
                        matrix.storage.Array[matrix.offset + i * matrix.strides[0] + j * matrix.strides[1]];
                }
            }
            return padded;
        }

        private Tensor<T> StrassenMultiply(Tensor<T> other)
        {
            int n = shape[0];
            Tensor<T> C = new Tensor<T>(n, n);

            if (n <= 64) // Threshold can be adjusted
            {
                return this.MatMul(other);
            }

            int k = n / 2;

            // Partition matrices
            Tensor<T> A11 = Slice((Start: 0, End: k, Step: null), (Start: 0, End: k, Step: null));
            Tensor<T> A12 = Slice((Start: 0, End: k, Step: null), (Start: k, End: n, Step: null));
            Tensor<T> A21 = Slice((Start: k, End: n, Step: null), (Start: 0, End: k, Step: null));
            Tensor<T> A22 = Slice((Start: k, End: n, Step: null), (Start: k, End: n, Step: null));

            Tensor<T> B11 = other.Slice((Start: 0, End: k, Step: null), (Start: 0, End: k, Step: null));
            Tensor<T> B12 = other.Slice((Start: 0, End: k, Step: null), (Start: k, End: n, Step: null));
            Tensor<T> B21 = other.Slice((Start: k, End: n, Step: null), (Start: 0, End: k, Step: null));
            Tensor<T> B22 = other.Slice((Start: k, End: n, Step: null), (Start: k, End: n, Step: null));

            // Compute M1 to M7 in parallel
            Tensor<T> M1 = null, M2 = null, M3 = null, M4 = null, M5 = null, M6 = null, M7 = null;

            Parallel.Invoke(
                () => { M1 = (A11.Add(A22)).StrassenMultiply(B11.Add(B22)); },
                () => { M2 = (A21.Add(A22)).StrassenMultiply(B11); },
                () => { M3 = A11.StrassenMultiply(B12.Subtract(B22)); },
                () => { M4 = A22.StrassenMultiply(B21.Subtract(B11)); },
                () => { M5 = (A11.Add(A12)).StrassenMultiply(B22); },
                () => { M6 = (A21.Subtract(A11)).StrassenMultiply(B11.Add(B12)); },
                () => { M7 = (A12.Subtract(A22)).StrassenMultiply(B21.Add(B22)); }
            );

            // Calculate the quadrants of the result matrix C
            Tensor<T> C11 = M1.Add(M4).Subtract(M5).Add(M7);
            Tensor<T> C12 = M3.Add(M5);
            Tensor<T> C21 = M2.Add(M4);
            Tensor<T> C22 = M1.Subtract(M2).Add(M3).Add(M6);

            // Combine the quadrants into the full matrix C
            C.SetSubMatrix(0, 0, C11);
            C.SetSubMatrix(0, k, C12);
            C.SetSubMatrix(k, 0, C21);
            C.SetSubMatrix(k, k, C22);

            return C;
        }

        // Helper method to set a submatrix into a matrix
        private void SetSubMatrix(int rowOffset, int colOffset, Tensor<T> subMatrix)
        {
            int subRows = subMatrix.shape[0];
            int subCols = subMatrix.shape[1];

            if (subMatrix.strides.Length == 2 && subMatrix.strides[1] == 1 && strides.Length == 2 && strides[1] == 1)
            {
                for (int i = 0; i < subRows; i++)
                {
                    Array.Copy(
                        sourceArray: subMatrix.storage.Array,
                        sourceIndex: subMatrix.offset + i * subMatrix.strides[0],
                        destinationArray: storage.Array,
                        destinationIndex: offset + (rowOffset + i) * strides[0] + colOffset * strides[1],
                        length: subCols
                    );
                }
                return;
            }

            for (int i = 0; i < subRows; i++)
            {
                for (int j = 0; j < subCols; j++)
                {
                    storage.Array[offset + (rowOffset + i) * strides[0] + (colOffset + j) * strides[1]] =
                        subMatrix.storage.Array[subMatrix.offset + i * subMatrix.strides[0] + j * subMatrix.strides[1]];
                }
            }
        }

    }
}
