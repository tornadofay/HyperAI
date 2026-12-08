using Microsoft.VisualBasic;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;

namespace HyperMath.src.Core.Tensor
{

    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        /// <summary>
        /// Squares each element of the tensor, returning a new tensor.
        /// </summary>
        /// <returns>A new tensor containing the squared values.</returns>
        public Tensor<T> Square()
        {
            //EnsureNotDisposed();
            var result = Multiply(this);

            //if (TotalSize >= ParallelizationThreshold)
            //{
            //    Parallel.For(0, TotalSize, i =>
            //    {
            //        result = this.Multiply(this);//Multiply(this.Data[i], this.Data[i]);
            //    });
            //}
            //else
            //{
            //    for (int i = 0; i < TotalSize; i++)
            //    {
            //        result._data[i] = T.Multiply(this._data[i], this._data[i]);
            //    }
            //}

            return result;
        }

        /// <summary>
        /// Squares each element of the tensor in place.
        /// </summary>
        /// <returns>This tensor instance.</returns>
        public Tensor<T> SquareInPlace()
        {
            //EnsureNotDisposed();
            this.MultiplyInPlace(this);
            //if (UseParallelization && TotalSize >= ParallelizationThreshold)
            //{
            //    Parallel.For(0, TotalSize, i =>
            //    {
            //        _data[i] = T.Multiply(_data[i], _data[i]);
            //    });
            //}
            //else
            //{
            //    for (int i = 0; i < TotalSize; i++)
            //    {
            //        _data[i] = T.Multiply(_data[i], _data[i]);
            //    }
            //}

            return this;
        }

        /// <summary>
        /// Creates a view of the squared tensor elements without allocating new memory.
        /// Only available for tensors that support efficient element-wise operations.
        /// </summary>
        /// <returns>A tensor view representing squared elements.</returns>
        public Tensor<T> SquareView()
        {
            //EnsureNotDisposed();

            return Multiply(this);
            // Create a custom view with a transformation function
            //return new Tensor<T>(
            //    data: _data,
            //    shape: Shape,
            //    strides: Strides,
            //    offset: Offset,
            //    isView: true,
            //    transformation: x => T.Multiply(x, x)
            //);
        }

        /// <summary>
        /// Optimized squaring for small tensors or specific numeric types.
        /// </summary>
        /// <returns>A new tensor containing the squared values.</returns>
        private Tensor<T> SquareSmall()
        {
            var result = new Tensor<T>(Shape);

            // Handle special cases for common numeric types
            if (typeof(T) == typeof(float))
            {
                var floatSpan = MemoryMarshal.Cast<T, float>(storage.Span.Slice(offset, totalSize));
                var resultFloatSpan = MemoryMarshal.Cast<T, float>(result.storage.Span.Slice(result.offset, result.totalSize));

                for (int i = 0; i < floatSpan.Length; i++)
                {
                    resultFloatSpan[i] = floatSpan[i] * floatSpan[i];
                }
            }
            else if (typeof(T) == typeof(double))
            {
                var doubleSpan = MemoryMarshal.Cast<T, double>(storage.Span.Slice(offset, totalSize));
                var resultDoubleSpan = MemoryMarshal.Cast<T, double>(result.storage.Span.Slice(result.offset, result.totalSize));

                for (int i = 0; i < doubleSpan.Length; i++)
                {
                    resultDoubleSpan[i] = doubleSpan[i] * doubleSpan[i];
                }
            }
            else
            {
                ReadOnlySpan<T> src = storage.Span;
                Span<T> dst = result.storage.Span;
                for (int i = 0; i < totalSize; i++)
                {
                    T v = src[offset + i];
                    dst[i] = v * v;
                }
            }

            return result;
        }

        /// <summary>
        /// Determines if the tensor should use the optimized small tensor implementation.
        /// </summary>
        private bool ShouldUseSmallOptimization()
        {
            return TotalSize <= ParallelizationThreshold ||
                   typeof(T) == typeof(float) ||
                   typeof(T) == typeof(double);
        }

        /// <summary>
        /// Extension method to provide a fluent interface for squaring operations.
        /// </summary>
        /// <param name="preferInPlace">If true, modifies the tensor in place when possible.</param>
        /// <param name="useView">If true, attempts to create a view instead of allocating new memory.</param>
        /// <returns>A tensor containing the squared values.</returns>
        public Tensor<T> Square(bool preferInPlace = false, bool useView = false)
        {
            //EnsureNotDisposed();

            if (preferInPlace && !_isView)
                return SquareInPlace();

            if (useView && _isView)
                return SquareView();

            if (ShouldUseSmallOptimization())
                return SquareSmall();

            return Square();
        }
    }

}
