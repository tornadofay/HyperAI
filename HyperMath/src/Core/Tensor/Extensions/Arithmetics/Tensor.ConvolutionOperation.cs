using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public async Task<Tensor<T>> ConvolveAsync(Tensor<T> kernel, PaddingType padding = PaddingType.Valid)
        {
            return await Task.Run(() => Convolve(kernel, padding));
        }

        public Tensor<T> Convolve(Tensor<T> kernel, PaddingType padding = PaddingType.Valid)
        {
            //EnsureNotDisposed();
           // kernel.EnsureNotDisposed();

            if (Rank != 2 || kernel.Rank != 2)
                throw new InvalidOperationException("Convolution requires both tensors to be 2D.");

            int padHeight = 0, padWidth = 0;
            int outputHeight, outputWidth;

            if (padding == PaddingType.Same)
            {
                padHeight = (kernel.shape[0] - 1) / 2;
                padWidth = (kernel.shape[1] - 1) / 2;
                outputHeight = shape[0];
                outputWidth = shape[1];
            }
            else // Valid padding
            {
                outputHeight = shape[0] - kernel.shape[0] + 1;
                outputWidth = shape[1] - kernel.shape[1] + 1;
            }

            var result = new Tensor<T>(outputHeight, outputWidth);

            for (int i = 0; i < outputHeight; i++)
            {
                for (int j = 0; j < outputWidth; j++)
                {
                    T sum = T.Zero;
                    for (int ki = 0; ki < kernel.shape[0]; ki++)
                    {
                        for (int kj = 0; kj < kernel.shape[1]; kj++)
                        {
                            int xi = i + ki - padHeight;
                            int yj = j + kj - padWidth;
                            if (xi >= 0 && xi < shape[0] && yj >= 0 && yj < shape[1])
                            {
                                sum += this[xi, yj] * kernel[ki, kj];
                            }
                        }
                    }
                    result[i, j] = sum;
                }
            }

            return result;
        }

    }
}
