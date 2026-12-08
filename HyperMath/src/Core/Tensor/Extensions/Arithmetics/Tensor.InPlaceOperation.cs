using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public void ElementWiseInPlaceOperation(Tensor<T> other, Func<T, T, T> operation)
        {
            //EnsureNotDisposed();
          //  other.EnsureNotDisposed();

            // Fast path: same-shape contiguous tensors.
            if (shape.SequenceEqual(other.shape) && IsContiguous() && other.IsContiguous())
            {
                var a = storage.Span;
                var b = other.storage.Span;
                int aOff = offset;
                int bOff = other.offset;
                for (int i = 0; i < totalSize; i++)
                {
                    int ai = aOff + i;
                    a[ai] = operation(a[ai], b[bOff + i]);
                }
                return;
            }

            // Get broadcasting information
            var broadcastInfo = GetBroadcastResult(other.shape, other.strides);
            int[] resultShape = broadcastInfo.ResultShape;

            // Ensure that the result shape matches the shape of 'this' tensor
            if (!this.shape.SequenceEqual(resultShape))
                throw new InvalidOperationException("Result shape after broadcasting must match the shape of the tensor being modified.");

            var stridesA = broadcastInfo.StridesA;
            var stridesB = broadcastInfo.StridesB;

            int resultSize = resultShape.Aggregate(1, (a, b) => a * b);
            var dataA = storage.Span;
            var dataB = other.storage.Span;
            var offsetA = offset;
            var offsetB = other.offset;

            if (resultSize >= ParallelizationThreshold)
            {
                Parallel.For(0, resultSize, i =>
                {
                    Span<T> a = storage.Span;
                    ReadOnlySpan<T> b = other.storage.Span;
                    int indexA = offsetA;
                    int indexB = offsetB;
                    int idx = i;
                    for (int dim = resultShape.Length - 1; dim >= 0; dim--)
                    {
                        int dimSize = resultShape[dim];
                        int currentIndex = dimSize <= 1 ? 0 : idx % dimSize;
                        if (dimSize > 1) idx /= dimSize;
                        indexA += stridesA[dim] * currentIndex;
                        indexB += stridesB[dim] * currentIndex;
                    }
                    a[indexA] = operation(a[indexA], b[indexB]);
                });
            }
            else
            {
                int rank = resultShape.Length;
                var idxArr = new int[rank];
                int indexA = offsetA;
                int indexB = offsetB;
                for (int i = 0; i < resultSize; i++)
                {
                    dataA[indexA] = operation(dataA[indexA], dataB[indexB]);
                    if (i + 1 >= resultSize) break;
                    for (int d = rank - 1; d >= 0; d--)
                    {
                        if (resultShape[d] <= 1) continue;
                        idxArr[d]++;
                        if (idxArr[d] < resultShape[d])
                        {
                            indexA += stridesA[d];
                            indexB += stridesB[d];
                            break;
                        }
                        indexA -= (resultShape[d] - 1) * stridesA[d];
                        indexB -= (resultShape[d] - 1) * stridesB[d];
                        idxArr[d] = 0;
                    }
                }
            }
        }

        public void AddInPlace(Tensor<T> other)
        {
            ElementWiseInPlaceOperation(other, (x, y) => x + y);
        }

        public void SubtractInPlace(Tensor<T> other)
        {
            ElementWiseInPlaceOperation(other, (x, y) => x - y);
        }

        public void MultiplyInPlace(Tensor<T> other)
        {
            ElementWiseInPlaceOperation(other, (x, y) => x * y);
        }

        public void DivideInPlace(Tensor<T> other)
        {
            ElementWiseInPlaceOperation(other, (x, y) => x / y);
        }

        /// <summary>this = this + (other * scale). Avoids a temporary tensor for contiguous same-shape inputs.</summary>
        public void AddScaledInPlace(Tensor<T> other, T scale)
        {
            ArgumentNullException.ThrowIfNull(other);
            if (shape.SequenceEqual(other.shape) && IsContiguous() && other.IsContiguous())
            {
                var dst = storage.Span;
                var src = other.storage.Span;
                int dOff = offset; int sOff = other.offset;
                for (int i = 0; i < totalSize; i++)
                    dst[dOff + i] = dst[dOff + i] + (src[sOff + i] * scale);
                return;
            }
            AddInPlace(other.MultiplyScalar(scale));
        }

        /// <summary>this = this - (other * scale). Avoids a temporary tensor for contiguous same-shape inputs.</summary>
        public void SubtractScaledInPlace(Tensor<T> other, T scale)
        {
            ArgumentNullException.ThrowIfNull(other);
            if (shape.SequenceEqual(other.shape) && IsContiguous() && other.IsContiguous())
            {
                var dst = storage.Span;
                var src = other.storage.Span;
                int dOff = offset; int sOff = other.offset;
                for (int i = 0; i < totalSize; i++)
                    dst[dOff + i] = dst[dOff + i] - (src[sOff + i] * scale);
                return;
            }
            SubtractInPlace(other.MultiplyScalar(scale));
        }

        public void ScalarInPlaceOperation(Func<T, T> operation, OperationType operationType)
        {
          //  EnsureNotDisposed();

            bool isContiguous = IsContiguous();

            if ((typeof(T) == typeof(float) || typeof(T) == typeof(double)) &&
                isContiguous &&
                operation.Method == ((Func<T, T>)(x => -x)).Method)
            {
                int vectorSize = Vector<T>.Count;
                int vectorizableLength = totalSize - (totalSize % vectorSize);

                if (totalSize >= ParallelizationThreshold)
                {
                    Parallel.For(0, vectorizableLength / vectorSize, index =>
                    {
                        int baseIndex = index * vectorSize;
                        int indexData = offset + baseIndex;

                        var vectorData = new Vector<T>(storage.Span.Slice(indexData, vectorSize));
                        var vectorResult = PerformVectorOperation(vectorData, operation, operationType);
                        vectorResult.CopyTo(storage.Span.Slice(indexData, vectorSize));
                    });
                    // Process remaining elements
                    for (int i = vectorizableLength; i < totalSize; i++)
                    {
                        int indexData = offset + i;
                        storage.Span[indexData] = operation(storage.Span[indexData]);
                    }
                }
                else
                {
                    int i = 0;
                    for (; i <= vectorizableLength - vectorSize; i += vectorSize)
                    {
                        int indexData = offset + i;

                        var vectorData = new Vector<T>(storage.Span.Slice(indexData, vectorSize));
                        var vectorResult = PerformVectorOperation(vectorData, operation, operationType);
                        vectorResult.CopyTo(storage.Span.Slice(indexData, vectorSize));
                    }
                    // Process remaining elements
                    for (; i < totalSize; i++)
                    {
                        int indexData = offset + i;
                        storage.Span[indexData] = operation(storage.Span[indexData]);
                    }
                }
            }
            else
            {
                if (IsContiguous())
                {
                    if (totalSize >= ParallelizationThreshold)
                    {
                        Parallel.For(0, totalSize, i =>
                        {
                            storage.Span[offset + i] = operation(storage.Span[offset + i]);
                        });
                    }
                    else
                    {
                        Span<T> span = storage.Span;
                        int start = offset;
                        for (int i = 0; i < totalSize; i++)
                        {
                            span[start + i] = operation(span[start + i]);
                        }
                    }
                }
                else
                {
                    var idx = new int[shape.Length];
                    int flat = offset;
                    int rank = shape.Length;
                    for (int i = 0; i < totalSize; i++)
                    {
                        storage.Span[flat] = operation(storage.Span[flat]);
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
                }
            }
        }

        public void MultiplyScalarInPlace(T scalar)
        {
            ScalarInPlaceOperation(x => x * scalar, OperationType.Multiply);
        }

        public void AddScalarInPlace(T scalar)
        {
            ScalarInPlaceOperation(x => x + scalar, OperationType.Add);
        }

        public void SubtractScalarInPlace(T scalar)
        {
            ScalarInPlaceOperation(x => x - scalar, OperationType.Subtract);
        }

        public void DivideScalarInPlace(T scalar)
        {
            ScalarInPlaceOperation(x => x / scalar, OperationType.Divide);
        }

        internal static void FusedAdamUpdate(
            Tensor<T> parameters, Tensor<T> gradients, Tensor<T> m, Tensor<T> v,
            T beta1, T beta2, T epsilon, T learningRate, int t)
        {
            // Fast path: contiguous same-shape tensors (no temporaries).
            if (parameters.IsContiguous() && gradients.IsContiguous() && m.IsContiguous() && v.IsContiguous()
                && parameters.shape.SequenceEqual(gradients.shape)
                && parameters.shape.SequenceEqual(m.shape)
                && parameters.shape.SequenceEqual(v.shape))
            {
                var p = parameters.storage.Span;
                var g = gradients.storage.Span;
                var ms = m.storage.Span;
                var vs = v.storage.Span;
                int po = parameters.offset;
                int go = gradients.offset;
                int mo = m.offset;
                int vo = v.offset;
                int n = parameters.totalSize;

                T oneMinusBeta1 = T.One - beta1;
                T oneMinusBeta2 = T.One - beta2;
                T tAsT = T.CreateChecked(t);
                T biasCorr1 = T.One - T.Pow(beta1, tAsT);
                T biasCorr2 = T.One - T.Pow(beta2, tAsT);

                for (int i = 0; i < n; i++)
                {
                    T gi = g[go + i];
                    T mi = ms[mo + i] * beta1 + gi * oneMinusBeta1;
                    T vi = vs[vo + i] * beta2 + (gi * gi) * oneMinusBeta2;
                    ms[mo + i] = mi;
                    vs[vo + i] = vi;

                    T mHat = mi / biasCorr1;
                    T vHat = vi / biasCorr2;
                    p[po + i] = p[po + i] - learningRate * mHat / (T.Sqrt(vHat) + epsilon);
                }
                return;
            }

            // Fallback: tensor ops (supports non-contiguous/broadcast edge cases).
            m.MultiplyScalarInPlace(beta1);
            m.AddScaledInPlace(gradients, T.One - beta1);
            v.MultiplyScalarInPlace(beta2);
            var gradSquared = gradients.Multiply(gradients);
            v.AddScaledInPlace(gradSquared, T.One - beta2);
            T tAsTF = T.CreateChecked(t);
            T bc1 = T.One - T.Pow(beta1, tAsTF);
            T bc2 = T.One - T.Pow(beta2, tAsTF);
            var mHatF = m.DivideScalar(bc1);
            var vHatF = v.DivideScalar(bc2);
            var denom = vHatF.ScalarOperation(x => T.Sqrt(x) + epsilon, OperationType.Other);
            var update = mHatF.ElementWiseOperation(denom, (mh, vh) => mh / vh, OperationType.Divide);
            parameters.SubtractScaledInPlace(update, learningRate);
        }
    }
}

