using System.Numerics;
using System.Runtime.CompilerServices;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public async Task<Tensor<T>> ElementWiseOperationAsync(Tensor<T> other, Func<T, T, T> operation, OperationType operationType)
        {
            return await Task.Run(() => ElementWiseOperation(other, operation, operationType));
        }

        public Tensor<T> ElementWiseOperation(Tensor<T> other, Func<T, T, T> operation, OperationType operationType)
        {
            // Validation
            //EnsureNotDisposed();
            ArgumentNullException.ThrowIfNull(other, nameof(other));
            ArgumentNullException.ThrowIfNull(operation, nameof(operation));
         //   other.EnsureNotDisposed();

            // Handle scalar operations efficiently
            if (IsScalar && other.IsScalar)
            {
                var resultData = new[] { operation(storage.Span[offset], other.storage.Span[other.offset]) };
                return CreateView(
                    resultData,
                    shape,
                    strides,
                    totalSize: 1,
                    offset: 0
                );
            }

            // Get broadcasting information
            var broadcastInfo = GetBroadcastResult(other.shape, other.strides);

            // Handle empty tensors
            if (broadcastInfo.ResultShape.Any(dim => dim == 0))
            {
                return CreateView(
                    Array.Empty<T>(),
                    broadcastInfo.ResultShape,
                    new int[broadcastInfo.ResultShape.Length],
                    totalSize: 0,
                    offset: 0
                );
            }

            try
            {
                return PerformElementWiseOperation(other, operation, operationType, broadcastInfo);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                throw new InvalidOperationException(
                    $"Element-wise operation failed for shapes [{string.Join(",", shape)}] and [{string.Join(",", other.shape)}]",
                    ex
                );
            }
        }

        private Tensor<T> PerformElementWiseOperation(Tensor<T> other, Func<T, T, T> operation, OperationType operationType, BroadcastResult broadcastInfo)
        {
            // Calculate result size with overflow checking
            int resultSize = broadcastInfo.ResultShape.Aggregate(1, (a, b) => checked(a * b));

            // Create an independent result tensor. This must not be a view of
            // the left-hand operand because the result has its own storage.
            // Filled by the selected operation path below.
            TensorStorage<T> resultStorage = AllocateStorage(resultSize, clear: false, out bool ownsStorage);
            int[] resultShape = broadcastInfo.ResultShape;
            int[] resultStrides = CalculateStrides(resultShape, isRowMajor);
            var result = new Tensor<T>(
                resultStorage,
                resultShape,
                resultStrides,
                resultSize,
                isRowMajor,
                0,
                ownsStorage);

            bool sameShapeContiguous = shape.SequenceEqual(other.shape) && IsContiguous() && other.IsContiguous();
            bool useOptimizedPath = sameShapeContiguous &&
                                    (typeof(T) == typeof(float) || typeof(T) == typeof(double)) &&
                                    operationType != OperationType.Other;

            if (useOptimizedPath)
            {
                ProcessOptimizedOperation(other, operation, operationType, result, resultSize);
            }
            else if (sameShapeContiguous)
            {
                ProcessContiguousSameShape(other, operation, operationType, result, resultSize);
            }
            else
            {
                ProcessStandardOperation(other, operation, broadcastInfo, result, resultSize, operationType);
            }

            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private bool ShouldUseOptimizedPath(Tensor<T> other, BroadcastResult broadcastInfo, OperationType operationType)
        {
            return shape.SequenceEqual(other.shape) &&
                   strides.SequenceEqual(other.strides) &&
                   IsContiguous() &&
                   other.IsContiguous() &&
                   (typeof(T) == typeof(float) || typeof(T) == typeof(double)) &&
                   operationType != OperationType.Other;
        }

        private T ClampValue(T value)
        {
            if (T.IsNaN(value) || T.IsInfinity(value))
                return T.Zero;

            if (T.Abs(value) < Epsilon)
                return T.Zero;

            if (T.Abs(value) > MaxValue)
                return T.CopySign(MaxValue, value);

            if (T.Abs(value) < MinValue)
                return T.CopySign(MinValue, value);

            return value;
        }

        private Vector<T> ClampVector(Vector<T> vector)
        {
            var resultArray = new T[Vector<T>.Count];
            for (int i = 0; i < Vector<T>.Count; i++)
            {
                resultArray[i] = ClampValue(vector[i]);
            }
            return new Vector<T>(resultArray);
        }

        private T PerformStableOperation(T a, T b, Func<T, T, T> operation, OperationType operationType)
        {
            try
            {
                T result;
                switch (operationType)
                {
                    case OperationType.Add:
                        // Prevent overflow by scaling down large values
                        if (T.Abs(a) > MaxValue / T.CreateChecked(2) || T.Abs(b) > MaxValue / T.CreateChecked(2))
                        {
                            T scale = T.Max(T.Abs(a), T.Abs(b));
                            result = (a / scale + b / scale) * scale;
                        }
                        else
                            result = a + b;
                        break;

                    case OperationType.Subtract:
                        // Similar overflow prevention for subtraction
                        if (T.Abs(a) > MaxValue / T.CreateChecked(2) || T.Abs(b) > MaxValue / T.CreateChecked(2))
                        {
                            T scale = T.Max(T.Abs(a), T.Abs(b));
                            result = (a / scale - b / scale) * scale;
                        }
                        else
                            result = a - b;
                        break;

                    case OperationType.Multiply:
                        // Prevent underflow/overflow in multiplication
                        if (T.Abs(a) < MinValue || T.Abs(b) < MinValue)
                            result = T.Zero;
                        else if (T.Log(T.Abs(a)) + T.Log(T.Abs(b)) > T.Log(MaxValue))
                            result = T.CopySign(MaxValue, a * T.CreateChecked(T.Sign(b)));
                        else
                            result = a * b;
                        break;

                    case OperationType.Divide:
                        // Enhanced division stability
                        if (T.Abs(b) < Epsilon)
                            result = T.Zero;
                        else if (T.Abs(a) > MaxValue)
                            result = T.CopySign(MaxValue, a * T.CreateChecked(T.Sign(b)));
                        else if (T.Abs(b) > MaxValue)
                            result = T.Zero;
                        else
                            result = a / b;
                        break;

                    default:
                        result = operation(a, b);
                        break;
                }

                return ClampValue(result);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                return T.Zero; // Fallback for numerical errors
            }
        }

        private Vector<T> PerformStableVectorOperation(Vector<T> vectorA, Vector<T> vectorB, OperationType operationType)
        {
            try
            {
                Vector<T> result;
                switch (operationType)
                {
                    case OperationType.Add:
                        result = vectorA + vectorB;
                        break;
                    case OperationType.Subtract:
                        result = vectorA - vectorB;
                        break;
                    case OperationType.Multiply:
                        result = vectorA * vectorB;
                        break;
                    case OperationType.Divide:
                        // Handle near-zero division
                        var mask = Vector.LessThan(Vector.Abs(vectorB), new Vector<T>(Epsilon));
                        var safeB = Vector.ConditionalSelect(mask, new Vector<T>(T.One), vectorB);
                        result = vectorA / safeB;
                        result = Vector.ConditionalSelect(mask, new Vector<T>(T.Zero), result);
                        break;
                    default:
                        throw new ArgumentException("Unsupported vector operation type");
                }

                return ClampVector(result);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                return new Vector<T>(T.Zero);
            }
        }

        private void ProcessContiguousSameShape(Tensor<T> other, Func<T, T, T> operation, OperationType operationType, Tensor<T> result, int resultSize)
        {
            var srcA = storage.Array;
            var srcB = other.storage.Array;
            var dst = result.storage.Array;
            int offA = offset;
            int offB = other.offset;
            int offR = result.offset;

            if (resultSize >= ParallelizationThreshold)
            {
                Parallel.For(0, resultSize, i =>
                {
                    dst[offR + i] = PerformStableOperation(srcA[offA + i], srcB[offB + i], operation, operationType);
                });
            }
            else
            {
                for (int i = 0; i < resultSize; i++)
                {
                    dst[offR + i] = PerformStableOperation(srcA[offA + i], srcB[offB + i], operation, operationType);
                }
            }
        }

        private void ProcessOptimizedOperation(Tensor<T> other, Func<T, T, T> operation, OperationType operationType, Tensor<T> result, int resultSize)
        {
            int vectorSize = Vector<T>.Count;
            int vectorizableLength = resultSize - (resultSize % vectorSize);

            if (resultSize >= ParallelizationThreshold)
            {
                Parallel.For(0, vectorizableLength / vectorSize, index =>
                {
                    int baseIndex = index * vectorSize;
                    var vectorA = new Vector<T>(storage.Span.Slice(offset + baseIndex, vectorSize));
                    var vectorB = new Vector<T>(other.storage.Span.Slice(other.offset + baseIndex, vectorSize));
                    var vectorResult = PerformStableVectorOperation(vectorA, vectorB, operationType);
                    vectorResult.CopyTo(result.storage.Span.Slice(result.offset + baseIndex, vectorSize));
                });

                // Handle remaining elements
                Parallel.For(vectorizableLength, resultSize, i =>
                {
                    result.storage.Span[result.offset + i] = PerformStableOperation(
                        storage.Span[offset + i],
                        other.storage.Span[other.offset + i],
                        operation,
                        operationType
                    );
                });
            }
            else
            {
                // Sequential processing
                int i = 0;
                for (; i <= vectorizableLength - vectorSize; i += vectorSize)
                {
                    var vectorA = new Vector<T>(storage.Span.Slice(offset + i, vectorSize));
                    var vectorB = new Vector<T>(other.storage.Span.Slice(other.offset + i, vectorSize));
                    var vectorResult = PerformStableVectorOperation(vectorA, vectorB, operationType);
                    vectorResult.CopyTo(result.storage.Span.Slice(result.offset + i, vectorSize));
                }

                for (; i < resultSize; i++)
                {
                    result.storage.Span[result.offset + i] = PerformStableOperation(
                        storage.Span[offset + i],
                        other.storage.Span[other.offset + i],
                        operation,
                        operationType
                    );
                }
            }
        }

        private void ProcessStandardOperation(Tensor<T> other, Func<T, T, T> operation, BroadcastResult broadcastInfo, Tensor<T> result, int resultSize, OperationType operationType)
        {
            if (resultSize >= ParallelizationThreshold)
            {
                var dstArr = result.storage.Array;
                var aArr = storage.Array;
                var bArr = other.storage.Array;
                int dstOff = result.offset;
                int aOff = offset;
                int bOff = other.offset;
                int rank = result.shape.Length;

                Parallel.ForEach(System.Collections.Concurrent.Partitioner.Create(0, resultSize), range =>
                {
                    var idx = new int[rank];
                    result.GetIndicesFromRawIndex(range.Item1, idx);
                    int flatA = GetFlatIndex(idx, broadcastInfo.StridesA, 0, result.shape, result.isRowMajor);
                    int flatB = GetFlatIndex(idx, broadcastInfo.StridesB, 0, other.shape, other.isRowMajor);
                    for (int i = range.Item1; i < range.Item2; i++)
                    {
                        try
                        {
                            dstArr[dstOff + i] = PerformStableOperation(
                                aArr[aOff + flatA],
                                bArr[bOff + flatB],
                                operation,
                                operationType
                            );
                        }
                        catch (DivideByZeroException)
                        {
                            dstArr[dstOff + i] = T.Zero;
                        }

                        if (i + 1 >= range.Item2) break;
                        if (result.isRowMajor)
                        {
                            for (int d = rank - 1; d >= 0; d--)
                            {
                                if (result.shape[d] <= 1) continue;
                                idx[d]++;
                                if (idx[d] < result.shape[d])
                                {
                                    flatA += broadcastInfo.StridesA[d];
                                    flatB += broadcastInfo.StridesB[d];
                                    break;
                                }
                                flatA -= (result.shape[d] - 1) * broadcastInfo.StridesA[d];
                                flatB -= (result.shape[d] - 1) * broadcastInfo.StridesB[d];
                                idx[d] = 0;
                            }
                        }
                        else
                        {
                            for (int d = 0; d < rank; d++)
                            {
                                if (result.shape[d] <= 1) continue;
                                idx[d]++;
                                if (idx[d] < result.shape[d])
                                {
                                    flatA += broadcastInfo.StridesA[d];
                                    flatB += broadcastInfo.StridesB[d];
                                    break;
                                }
                                flatA -= (result.shape[d] - 1) * broadcastInfo.StridesA[d];
                                flatB -= (result.shape[d] - 1) * broadcastInfo.StridesB[d];
                                idx[d] = 0;
                            }
                        }
                    }
                });
            }
            else
            {
                var resultSpan = result.storage.Span.Slice(result.offset);
                var thisSpan = storage.Span.Slice(offset);
                var otherSpan = other.storage.Span.Slice(other.offset);
                var idx = new int[result.shape.Length];
                int rank = result.shape.Length;
                int flatA = 0;
                int flatB = 0;

                for (int i = 0; i < resultSize; i++)
                {
                    try
                    {
                        resultSpan[i] = PerformStableOperation(
                            thisSpan[flatA],
                            otherSpan[flatB],
                            operation,
                            operationType
                        );
                    }
                    catch (DivideByZeroException)
                    {
                        resultSpan[i] = T.Zero;
                    }

                    if (i + 1 >= resultSize) break;
                    if (result.isRowMajor)
                    {
                        for (int d = rank - 1; d >= 0; d--)
                        {
                            if (result.shape[d] <= 1) continue;
                            idx[d]++;
                            if (idx[d] < result.shape[d])
                            {
                                flatA += broadcastInfo.StridesA[d];
                                flatB += broadcastInfo.StridesB[d];
                                break;
                            }
                            flatA -= (result.shape[d] - 1) * broadcastInfo.StridesA[d];
                            flatB -= (result.shape[d] - 1) * broadcastInfo.StridesB[d];
                            idx[d] = 0;
                        }
                    }
                    else
                    {
                        for (int d = 0; d < rank; d++)
                        {
                            if (result.shape[d] <= 1) continue;
                            idx[d]++;
                            if (idx[d] < result.shape[d])
                            {
                                flatA += broadcastInfo.StridesA[d];
                                flatB += broadcastInfo.StridesB[d];
                                break;
                            }
                            flatA -= (result.shape[d] - 1) * broadcastInfo.StridesA[d];
                            flatB -= (result.shape[d] - 1) * broadcastInfo.StridesB[d];
                            idx[d] = 0;
                        }
                    }
                }
            }
        }

        private Vector<T> PerformVectorOperation(Vector<T> vectorA, Vector<T> vectorB, Func<T, T, T> operation, OperationType operationType)
        {
            return operationType switch
            {
                OperationType.Add => vectorA + vectorB,
                OperationType.Subtract => vectorA - vectorB,
                OperationType.Multiply => vectorA * vectorB,
                OperationType.Divide => vectorA / vectorB,
                _ => PerformCustomVectorOperation(vectorA, vectorB, operation)
            };
        }

        private Vector<T> PerformCustomVectorOperation(Vector<T> vectorA, Vector<T> vectorB, Func<T, T, T> operation)
        {
            var resultArray = new T[Vector<T>.Count];
            for (int i = 0; i < Vector<T>.Count; i++)
            {
                resultArray[i] = operation(vectorA[i], vectorB[i]);
            }
            return new Vector<T>(resultArray);
        }


        // Basic arithmetic operations
        public Tensor<T> Add(Tensor<T> other)
        {
            ArgumentNullException.ThrowIfNull(other);
            return ElementWiseOperation(other, (x, y) => x + y, OperationType.Add);
        }

        public Tensor<T> Subtract(Tensor<T> other)
        {
            ArgumentNullException.ThrowIfNull(other);
            return ElementWiseOperation(other, (x, y) => x - y, OperationType.Subtract);
        }

        public Tensor<T> Multiply(Tensor<T> other)
        {
            ArgumentNullException.ThrowIfNull(other);
            return ElementWiseOperation(other, (x, y) => x * y, OperationType.Multiply);
        }

        public Tensor<T> Divide(Tensor<T> other)
        {
            ArgumentNullException.ThrowIfNull(other);
            if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            {
                // Handle division by zero for floating-point types
                return ElementWiseOperation(other, (x, y) =>
                    EqualityComparer<T>.Default.Equals(y, T.Zero) ? T.Zero : x / y,
                    OperationType.Divide);
            }
            return ElementWiseOperation(other, (x, y) => x / y, OperationType.Divide);
        }

        public static Tensor<T> operator +(Tensor<T> a, Tensor<T> b)
        {
            return a.Add(b);
        }

        public static Tensor<T> operator -(Tensor<T> a, Tensor<T> b)
        {
            return a.Subtract(b);
        }

        public static Tensor<T> operator *(Tensor<T> a, Tensor<T> b)
        {
            return a.Multiply(b);
        }

        public static Tensor<T> operator /(Tensor<T> a, Tensor<T> b)
        {
            return a.Divide(b);
        }

    }
}
