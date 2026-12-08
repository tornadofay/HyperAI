using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {


        public Tensor<T> ScalarOperation(Func<T, T> operation, OperationType operationType)
        {
            ArgumentNullException.ThrowIfNull(operation);
            //EnsureNotDisposed();

            // Create result tensor with same shape (filled by the operation below).
            TensorStorage<T> resultStorage = AllocateStorage(totalSize, clear: false, out bool ownsStorage);
            T[] resultData = resultStorage.Array;
            var offsetResult = 0;

            bool isContiguous = IsContiguous();
            bool canUseSIMD = (typeof(T) == typeof(float) || typeof(T) == typeof(double)) &&
                              isContiguous &&
                              IsSimdCompatibleOperation(operation, operationType);

            try
            {
                if (canUseSIMD)
                {
                    ProcessWithSIMD(operation, operationType, resultData, offsetResult);
                }
                else
                {
                    ProcessWithoutSIMD(operation, resultData, offsetResult);
                }

                // Perform numerical stability checks
                ValidateResults(resultData);

                // Result is filled in logical order into a contiguous buffer.
                int[] resultStrides = CalculateStrides(shape, isRowMajor);
                return new Tensor<T>(resultStorage, (int[])shape.Clone(), resultStrides,
                                   totalSize, isRowMajor, offsetResult, ownsStorage);
            }
            catch (OverflowException ex)
            {
                //throw new TensorOperationException("Scalar operation resulted in overflow", ex);
                throw;
            }
            catch (DivideByZeroException ex)
            {
                // throw new TensorOperationException("Division by zero encountered", ex);
                throw;
            }
        }

        private void ProcessWithSIMD(Func<T, T> operation, OperationType operationType,
                                    T[] resultData, int offsetResult)
        {
            int vectorSize = Vector<T>.Count;
            int vectorizableLength = totalSize - (totalSize % vectorSize);

            if (totalSize >= ParallelizationThreshold)
            {
                Parallel.For(0, (vectorizableLength / vectorSize), new ParallelOptions
                {
                    MaxDegreeOfParallelism = Environment.ProcessorCount
                }, index =>
                {
                    ProcessVectorizedChunk(index, vectorSize, operation, operationType,
                                         resultData, offsetResult);
                });
            }
            else
            {
                for (int i = 0; i < vectorizableLength; i += vectorSize)
                {
                    ProcessVectorizedChunk(i / vectorSize, vectorSize, operation, operationType,
                                         resultData, offsetResult);
                }
            }

            // Handle remaining elements
            ProcessRemainingElements(vectorizableLength, operation, resultData, offsetResult);
        }

        private void ProcessWithoutSIMD(Func<T, T> operation, T[] resultData, int offsetResult)
        {
            if (IsContiguous())
            {
                var src = storage.Array;
                int srcOff = offset;
                if (totalSize >= ParallelizationThreshold)
                {
                    Parallel.For(0, totalSize, i =>
                    {
                        resultData[offsetResult + i] = SafeOperation(operation, src[srcOff + i]);
                    });
                }
                else
                {
                    for (int i = 0; i < totalSize; i++)
                        resultData[offsetResult + i] = SafeOperation(operation, src[srcOff + i]);
                }
                return;
            }

            if (totalSize >= ParallelizationThreshold)
            {
                var srcArr = storage.Array;
                int rank = shape.Length;
                Parallel.ForEach(System.Collections.Concurrent.Partitioner.Create(0, totalSize), range =>
                {
                    var idx = new int[rank];
                    GetIndicesFromRawIndex(range.Item1, idx);
                    int flat = GetFlatIndex(idx, strides, offset, shape, isRowMajor);
                    for (int i = range.Item1; i < range.Item2; i++)
                    {
                        resultData[offsetResult + i] = SafeOperation(operation, srcArr[flat]);
                        if (i + 1 >= range.Item2) break;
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
                });
            }
            else
            {
                var idx = new int[shape.Length];
                int flat = offset;
                int rank = shape.Length;
                for (int i = 0; i < totalSize; i++)
                {
                    resultData[offsetResult + i] = SafeOperation(operation, storage.Array[flat]);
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

        private void ProcessVectorizedChunk(int chunkIndex, int vectorSize, Func<T, T> operation, OperationType operationType, T[] resultData, int offsetResult)
        {
            int baseIndex = chunkIndex * vectorSize;
            int indexData = offset + baseIndex;
            int indexResult = offsetResult + baseIndex;

            var vectorData = new Vector<T>(storage.Span.Slice(indexData, vectorSize));
            var vectorResult = PerformVectorOperation(vectorData, operation, operationType);
            vectorResult.CopyTo(resultData.AsSpan(indexResult, vectorSize));
        }


        private void ProcessRemainingElements(int vectorizableLength, Func<T, T> operation, T[] resultData, int offsetResult)
        {
            // SIMD path is only used for contiguous tensors.
            var src = storage.Span;
            int srcOff = offset;
            for (int i = vectorizableLength; i < totalSize; i++)
            {
                resultData[offsetResult + i] = SafeOperation(operation, src[srcOff + i]);
            }
        }

        private T SafeOperation(Func<T, T> operation, T value)
        {
            try
            {
                // Propagate NaN/Infinity like standard IEEE-754 math. Silently
                // replacing them (e.g. NaN -> 0) hides numerical problems and
                // breaks the documented behaviour of activations such as
                // Sigmoid, ReLU and Tanh on special inputs.
                return operation(value);
            }
            catch (DivideByZeroException)
            {
                return value;
            }
            catch (OverflowException)
            {
                return T.IsPositive(value) ? MaxValue : MinValue;
            }
        }

        private bool IsSimdCompatibleOperation(Func<T, T> operation, OperationType operationType)
        {
            // Check if the operation is one of our known SIMD-compatible operations
            return operationType switch
            {
                OperationType.Negate => operation.Method == ((Func<T, T>)(x => -x)).Method,
                OperationType.Add => operation.Method.Name.Contains("Add"),
                OperationType.Multiply => operation.Method.Name.Contains("Multiply"),
                _ => false
            };
        }

        private void ValidateResults(T[] results)
        {
            // Intentionally a no-op. Element-wise math must be allowed to produce
            // NaN/Infinity; callers decide how to handle non-finite values.
            _ = results;
        }

        // Enhanced scalar operation methods with numerical stability
        public Tensor<T> AddScalar(T scalar)
        {
            if (T.IsNaN(scalar) || T.IsInfinity(scalar))
            {
                throw new ArgumentException("Scalar value must be a valid number", nameof(scalar));
            }
            return ScalarOperation(x => ClampAdd(x, scalar), OperationType.Add);
        }

        public Tensor<T> SubtractScalar(T scalar)
        {
            if (T.IsNaN(scalar) || T.IsInfinity(scalar))
            {
                throw new ArgumentException("Scalar value must be a valid number", nameof(scalar));
            }
            return ScalarOperation(x => ClampSubtract(x, scalar), OperationType.Subtract);
        }

        public Tensor<T> MultiplyScalar(T scalar)
        {
            if (T.IsNaN(scalar) || T.IsInfinity(scalar))
            {
                throw new ArgumentException("Scalar value must be a valid number", nameof(scalar));
            }
            return ScalarOperation(x => ClampMultiply(x, scalar), OperationType.Multiply);
        }

        public Tensor<T> DivideScalar(T scalar)
        {
            if (T.IsNaN(scalar) || T.IsInfinity(scalar) || T.IsZero(scalar))
            {
                throw new ArgumentException("Invalid scalar value for division", nameof(scalar));
            }
            return ScalarOperation(x => ClampDivide(x, scalar), OperationType.Divide);
        }

        // Numerical stability helper methods
        private static T ClampAdd(T a, T b)
        {
            if (T.IsPositive(b) && a > MaxValue - b) return MaxValue;
            if (T.IsNegative(b) && a < MinValue - b) return MinValue;
            return a + b;
        }

        private static T ClampSubtract(T a, T b)
        {
            if (T.IsNegative(b) && a > MaxValue + b) return MaxValue;
            if (T.IsPositive(b) && a < MinValue + b) return MinValue;
            return a - b;
        }

        private static T ClampMultiply(T a, T b)
        {
            if (T.Abs(b) > T.One)
            {
                if (T.IsPositive(a) && a > MaxValue / b) return MaxValue;
                if (T.IsNegative(a) && a < MinValue / b) return MinValue;
            }
            return a * b;
        }

        private static T ClampDivide(T a, T b)
        {
            if (T.Abs(b) < Epsilon)
            {
                return T.IsPositive(a) ? MaxValue : MinValue;
            }
            if (T.Abs(b) < T.One)
            {
                if (T.IsPositive(a) && a > MaxValue * b) return MaxValue;
                if (T.IsNegative(a) && a < MinValue * b) return MinValue;
            }
            return a / b;
        }

        public async Task<Tensor<T>> ScalarOperationAsync(Func<T, T> operation, OperationType operationType)
        {
            return await Task.Run(() => ScalarOperation(operation, operationType));
        }

        private Vector<T> PerformVectorOperation(Vector<T> vectorData, Func<T, T> operation, OperationType operationType)
        {
            if (operationType == OperationType.Negate)
            {
                return -vectorData;
            }
            else
            {
                // Fallback to element-wise operation
                T[] resultArray = new T[Vector<T>.Count];
                for (int i = 0; i < Vector<T>.Count; i++)
                {
                    resultArray[i] = operation(vectorData[i]);
                }
                return new Vector<T>(resultArray);
            }
        }

        //public Tensor<T> AddScalar(T scalar)
        //{
        //    return ScalarOperation((x) => x + scalar, OperationType.Add);
        //}

        //public Tensor<T> SubtractScalar(T scalar)
        //{
        //    return ScalarOperation((x) => x - scalar, OperationType.Subtract);
        //}

        //public Tensor<T> MultiplyScalar(T scalar)
        //{
        //    return ScalarOperation((x) => x * scalar, OperationType.Multiply);
        //}

        //public Tensor<T> DivideScalar(T scalar)
        //{
        //    return ScalarOperation((x) => x / scalar, OperationType.Divide);
        //}

        public static Tensor<T> operator +(Tensor<T> a, T scalar)
        {
            return a.AddScalar(scalar);
        }

        public static Tensor<T> operator +(T scalar, Tensor<T> a)
        {
            return a.AddScalar(scalar);
        }

        public static Tensor<T> operator -(Tensor<T> a, T scalar)
        {
            return a.SubtractScalar(scalar);
        }

        public static Tensor<T> operator -(T scalar, Tensor<T> a)
        {
            return a.Negate().AddScalar(scalar);
        }

        public static Tensor<T> operator *(Tensor<T> a, T scalar)
        {
            return a.MultiplyScalar(scalar);
        }

        public static Tensor<T> operator *(T scalar, Tensor<T> a)
        {
            return a.MultiplyScalar(scalar);
        }

        public static Tensor<T> operator /(Tensor<T> a, T scalar)
        {
            return a.DivideScalar(scalar);
        }

        public static Tensor<T> operator /(T scalar, Tensor<T> a)
        {
            return a.Reciprocal().MultiplyScalar(scalar);
        }
    }
}
