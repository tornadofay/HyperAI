using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text;

namespace HyperMath.src.Core.Tensor
{
    public enum BroadcastingOptimizationHint
    {
        Default,
        PreferSpeed,    // Optimizes for computational speed, potentially using more memory
        PreferMemory    // Optimizes for memory usage, potentially sacrificing some speed
    }

    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private static readonly LruCache<BroadcastCacheKey, BroadcastResult> BroadcastCache = new(capacity: 1024);
        private static readonly DimensionResolver DimensionResolver1 = new(cacheLifetimeMs: 5000);
        private static readonly BroadcastingMetrics Metrics = new();


        /// <summary>
        /// Broadcasting Rules:
        /// 1. Arrays with fewer dimensions are padded with ones on the left
        /// 2. Two dimensions are compatible when:
        ///    - they are equal, or
        ///    - one of them is 1
        /// 3. Arrays can't be broadcast if the dimensions don't match these rules
        /// </summary>
        public Tensor<T> BroadcastTo(int[] targetShape, BroadcastingOptimizationHint hint = BroadcastingOptimizationHint.Default)
        {
            //EnsureNotDisposed();
            ArgumentNullException.ThrowIfNull(targetShape);

            try
            {
                Metrics.StartTimer("BroadcastTo");
                Metrics.IncrementOperation("BroadcastAttempts");

                // Resolve and validate target shape
                var resolvedShape = DimensionResolver1.ResolveShape(targetShape);
                ValidateTargetShape(resolvedShape);

                // Quick return for identical shapes
                if (shape.SequenceEqual(resolvedShape))
                {
                    Metrics.IncrementOperation("IdenticalShapeOptimization");
                    return this;
                }

                var result = hint switch
                {
                    BroadcastingOptimizationHint.PreferSpeed => BroadcastToSpeed(resolvedShape),
                    BroadcastingOptimizationHint.PreferMemory => BroadcastToMemory(resolvedShape),
                    _ => BroadcastToDefault(resolvedShape)
                };

                Metrics.IncrementOperation("SuccessfulBroadcasts");
                return result;
            }
            catch (Exception ex)
            {
                Metrics.IncrementOperation("FailedBroadcasts");
                throw new BroadcastException(
                    $"Broadcasting failed: {ex.Message}",
                    shape,
                    targetShape,
                    null);
            }
            finally
            {
                Metrics.StopTimer("BroadcastTo");
            }
        }

        public async Task<Tensor<T>> BroadcastToAsync(int[] targetShape, BroadcastingOptimizationHint hint = BroadcastingOptimizationHint.Default, CancellationToken cancellationToken = default)
        {
            //EnsureNotDisposed();

            // Use the thread pool for the computation if the tensor is large enough
            if (!IsLargeEnoughForAsync())
            {
                return BroadcastTo(targetShape, hint);
            }

            try
            {
                return await Task.Run(() =>
                {
                    var resolvedShape = ResolveNegativeDimensions(targetShape);
                    ValidateTargetShape(resolvedShape);

                    if (shape.SequenceEqual(resolvedShape))
                    {
                        return this;
                    }

                    cancellationToken.ThrowIfCancellationRequested();

                    return hint switch
                    {
                        BroadcastingOptimizationHint.PreferSpeed => BroadcastToSpeed(resolvedShape),
                        BroadcastingOptimizationHint.PreferMemory => BroadcastToMemory(resolvedShape),
                        _ => BroadcastToDefault(resolvedShape)
                    };
                }, cancellationToken);
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException(
                    $"Async broadcasting failed from shape [{string.Join(",", shape)}] to [{string.Join(",", targetShape)}]",
                    ex);
            }
        }

        private Tensor<T> BroadcastToDefault(int[] targetShape)
        {
            try
            {
                Metrics.StartTimer("DefaultBroadcast");

                if (IsScalar)
                {
                    Metrics.IncrementOperation("ScalarBroadcasts");
                    return CreateScalarBroadcast(targetShape);
                }

                if (IsEmpty)
                {
                    throw new BroadcastException(
                        "Cannot broadcast empty tensor",
                        shape,
                        targetShape,
                        null);
                }

                // Get padded shape and validate
                int[] paddedShape = shape.Length == targetShape.Length ?
                    shape :
                    PadShape(shape, targetShape.Length);

                try
                {
                    ValidateBroadcastShapes(paddedShape, targetShape);
                }
                catch (Exception ex)
                {
                    throw new BroadcastException(
                        ex.Message,
                        paddedShape,
                        targetShape,
                        null);
                }

                // Calculate broadcast shapes and strides
                var resultShape = BroadcastShapes(paddedShape, targetShape).ToArray();
                var stridesA = GetBroadcastStrides(paddedShape, resultShape,
                    shape.Length == targetShape.Length ? strides : PadStrides(strides, targetShape.Length));

                return CreateView(resultShape, stridesA, CalculateTotalSize(resultShape), offset);
            }
            finally
            {
                Metrics.StopTimer("DefaultBroadcast");
            }
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void PadStrides(ReadOnlySpan<int> strides, Span<int> target)
        {
            int offset = target.Length - strides.Length;
            target.Slice(0, offset).Fill(1);  // or 0, depending on your broadcasting logic
            strides.CopyTo(target.Slice(offset));
        }

        private static int[] PadStrides(int[] strides, int targetRank)
        {
            if (strides.Length >= targetRank)
                return strides;

            var padded = new int[targetRank];
            int offset = targetRank - strides.Length;
            Array.Fill(padded, 1, 0, offset);
            Array.Copy(strides, 0, padded, offset, strides.Length);
            return padded;
        }

        private static readonly object _cacheSync = new object();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal BroadcastResult GetBroadcastResult(ReadOnlySpan<int> otherShape, ReadOnlySpan<int> otherStrides)
        {
            if (otherShape.IsEmpty || otherStrides.IsEmpty)
                throw new ArgumentException("Shape and strides cannot be empty.");

            if (IsScalar)
                return HandleSpecialCaseBroadcast(otherShape, otherStrides);

            if (shape.Length == 0)
                ThrowEmptyTensorBroadcastException();

            int maxRank = Math.Max(shape.Length, otherShape.Length);

            // Use stackalloc for small arrays to avoid heap allocations
            Span<int> paddedShapeA = stackalloc int[maxRank];
            Span<int> paddedShapeB = stackalloc int[maxRank];
            PadShape(shape, paddedShapeA);
            PadShape(otherShape, paddedShapeB);

            // Note: do not cache by shape only; broadcast strides depend on source strides/layout.
            ValidateBroadcastShapes(paddedShapeA, paddedShapeB);

            Span<int> resultShape = stackalloc int[maxRank];
            BroadcastShapes(paddedShapeA, paddedShapeB, resultShape);

            Span<int> stridesA = stackalloc int[maxRank];
            Span<int> stridesB = stackalloc int[maxRank];
            Span<int> paddedStrides = stackalloc int[maxRank];
            Span<int> paddedOtherStrides = stackalloc int[maxRank];

            PadStrides(strides, paddedStrides);
            PadStrides(otherStrides, paddedOtherStrides);
            GetBroadcastStrides(paddedShapeA, resultShape, paddedStrides, stridesA);
            GetBroadcastStrides(paddedShapeB, resultShape, paddedOtherStrides, stridesB);

            return new BroadcastResult(
                resultShape.ToArray(),
                stridesA.ToArray(),
                stridesB.ToArray());
        }

        //internal BroadcastResult GetBroadcastResult(int[] otherShape, int[] otherStrides)
        //{
        //    ArgumentNullException.ThrowIfNull(otherShape);
        //    ArgumentNullException.ThrowIfNull(otherStrides);

        //    if (IsScalar)
        //    {
        //        return HandleSpecialCaseBroadcast(otherShape, otherStrides);
        //    }

        //    if (shape.Length == 0)
        //    {
        //        ThrowEmptyTensorBroadcastException();
        //    }

        //    var maxRank = Math.Max(shape.Length, otherShape.Length);
        //    var paddedShapeA = PadShape(shape, maxRank);
        //    var paddedShapeB = PadShape(otherShape, maxRank);
        //    var cacheKey = new BroadcastCacheKey(paddedShapeA, paddedShapeB);

        //    if (!BroadcastCache.TryGet(cacheKey, out var result))
        //    {
        //        try
        //        {
        //            lock (_cacheSync)
        //            {
        //                if (!BroadcastCache.TryGet(cacheKey, out result))
        //                {
        //                    ValidateBroadcastShapes(paddedShapeA, paddedShapeB);
        //                    var resultShape = BroadcastShapes(paddedShapeA, paddedShapeB).ToArray();
        //                    var stridesA = GetBroadcastStrides(paddedShapeA, resultShape, PadStrides(strides, maxRank));
        //                    var stridesB = GetBroadcastStrides(paddedShapeB, resultShape, PadStrides(otherStrides, maxRank));
        //                    result = new BroadcastResult(resultShape, stridesA, stridesB);
        //                    BroadcastCache.Add(cacheKey, result);
        //                }
        //            }
        //        }
        //        catch (Exception ex)
        //        {
        //            throw new InvalidOperationException($"Broadcasting failed for shapes [{String.Join(",", shape)}] and [{String.Join(",", otherShape)}]", ex);
        //        }
        //    }

        //    return result;
        //}


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private bool IsLargeEnoughForSIMD()
        {
            const int SIMD_THRESHOLD = 1024; // Adjust based on benchmarks
            return shape.Aggregate(1L, (a, b) => a * b) >= SIMD_THRESHOLD;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private bool IsLargeEnoughForAsync()
        {
            const int ASYNC_THRESHOLD = 1000000; // Configurable threshold
            return shape.Aggregate(1L, (a, b) => a * b) >= ASYNC_THRESHOLD;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private int[] ResolveNegativeDimensions(int[] targetShape)
        {
            // Rent array from pool
            int[] resolvedShape = ArrayPool<int>.Shared.Rent(targetShape.Length);
            try
            {
                int negativeIndex = -1;
                long knownDimensionsProduct = 1;

                // First pass: calculate product of known dimensions and find negative dimension
                for (int i = 0; i < targetShape.Length; i++)
                {
                    if (targetShape[i] < -1)
                    {
                        throw new ArgumentException(
                            $"Invalid negative dimension {targetShape[i]} at index {i}. Only -1 is allowed for inference.",
                            nameof(targetShape));
                    }
                    else if (targetShape[i] == -1)
                    {
                        if (negativeIndex != -1)
                        {
                            throw new ArgumentException(
                                "Only one negative dimension can be specified for inference.",
                                nameof(targetShape));
                        }
                        negativeIndex = i;
                    }
                    else
                    {
                        resolvedShape[i] = targetShape[i];
                        knownDimensionsProduct *= targetShape[i];
                    }
                }

                // If we found a negative dimension, calculate its value
                if (negativeIndex != -1)
                {
                    long totalElements = shape.Aggregate(1L, (a, b) => a * b);
                    if (knownDimensionsProduct == 0)
                    {
                        resolvedShape[negativeIndex] = 0;
                    }
                    else if (totalElements % knownDimensionsProduct != 0)
                    {
                        throw new ArgumentException(
                            "Cannot infer dimension size: total size is not divisible by known dimensions product.",
                            nameof(targetShape));
                    }
                    else
                    {
                        long inferredDimension = totalElements / knownDimensionsProduct;
                        if (inferredDimension > int.MaxValue)
                        {
                            throw new ArgumentException(
                                "Inferred dimension exceeds maximum tensor dimension size.",
                                nameof(targetShape));
                        }
                        resolvedShape[negativeIndex] = (int)inferredDimension;
                    }
                }
                else
                {
                    Array.Copy(targetShape, resolvedShape, targetShape.Length);
                }

                int[] result = new int[targetShape.Length];
                Array.Copy(resolvedShape, result, targetShape.Length);
                return result;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(resolvedShape);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private Tensor<T> BroadcastToSpeed(int[] targetShape)
        {
            // Optimized for speed: minimize bounds checking, use SIMD where possible
            if (IsScalar)
            {
                return CreateScalarBroadcast(targetShape);
            }

            if (IsEmpty)
            {
                ThrowEmptyTensorBroadcastException();
            }

            // Optimize for common case where target rank equals current rank
            int[] paddedShape = shape.Length == targetShape.Length ?
                shape :
                PadShape(shape, targetShape.Length);

            ValidateBroadcastShapes(paddedShape, targetShape);
            var resultShape = BroadcastShapes(paddedShape, targetShape).ToArray();
            var stridesA = GetBroadcastStrides(paddedShape, resultShape,
                shape.Length == targetShape.Length ? strides : PadStrides(strides, targetShape.Length));

            return CreateView(resultShape, stridesA, CalculateTotalSize(resultShape), offset);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private Tensor<T> BroadcastToMemory(int[] targetShape)
        {
            // Optimized for memory: reuse arrays where possible, minimize allocations
            if (IsScalar)
            {
                return CreateScalarBroadcast(targetShape);
            }

            if (IsEmpty)
            {
                ThrowEmptyTensorBroadcastException();
            }

            int[] paddedShape = null;
            int[] resultShape = null;
            int[] stridesA = null;
            int[] finalShape = null, finalStrides = null;

            try
            {
                // Rent arrays from pool
                paddedShape = ArrayPool<int>.Shared.Rent(targetShape.Length);
                resultShape = ArrayPool<int>.Shared.Rent(targetShape.Length);
                stridesA = ArrayPool<int>.Shared.Rent(targetShape.Length);

                // Perform broadcasting calculations
                if (shape.Length == targetShape.Length)
                {
                    Array.Copy(shape, paddedShape, shape.Length);
                }
                else
                {
                    PadShapeInPlace(shape, paddedShape);
                }

                ValidateBroadcastShapes(paddedShape, targetShape);
                BroadcastShapesInPlace(paddedShape, targetShape, resultShape);
                GetBroadcastStridesInPlace(paddedShape, resultShape,
                    shape.Length == targetShape.Length ? strides : PadStrides(strides, targetShape.Length),
                    stridesA);

                // Metadata arrays must not be pooled because the tensor keeps references to them.
                finalShape = new int[targetShape.Length];
                finalStrides = new int[targetShape.Length];
                Array.Copy(resultShape, finalShape, targetShape.Length);
                Array.Copy(stridesA, finalStrides, targetShape.Length);

                return CreateView(finalShape, finalStrides, CalculateTotalSize(finalShape), offset);
            }
            finally
            {
                // Return scratch arrays to pool.
                if (paddedShape != null) ArrayPool<int>.Shared.Return(paddedShape);
                if (resultShape != null) ArrayPool<int>.Shared.Return(resultShape);
                if (stridesA != null) ArrayPool<int>.Shared.Return(stridesA);
            }
        }


        private static int CalculateTotalSize(int[] shape)
        {
            long size = 1;
            for (int i = 0; i < shape.Length; i++)
            {
                try
                {
                    checked
                    {
                        size *= shape[i];
                        if (size > int.MaxValue)
                            throw new OverflowException();
                    }
                }
                catch (OverflowException)
                {
                    throw new BroadcastException(
                        "Broadcast result size exceeds maximum tensor size",
                        shape,
                        null,
                        i);
                }
            }
            return (int)size;
        }

        // In-place versions of shape operations for memory-optimized path
        private static void PadShapeInPlace(int[] source, int[] target)
        {
            int offset = target.Length - source.Length;
            Array.Fill(target, 1, 0, offset);
            Array.Copy(source, 0, target, offset, source.Length);
        }

        private static void BroadcastShapesInPlace(int[] shapeA, int[] shapeB, int[] result)
        {
            for (int i = 0; i < shapeA.Length; i++)
            {
                int dimA = shapeA[i];
                int dimB = shapeB[i];

                if (dimA == 0 || dimB == 0)
                {
                    result[i] = 0;
                }
                else if (dimA == dimB || dimA == 1)
                {
                    result[i] = dimB;
                }
                else if (dimB == 1)
                {
                    result[i] = dimA;
                }
                else
                {
                    ThrowBroadcastShapeException(shapeA, shapeB, i);
                }
            }
        }

        private static void GetBroadcastStridesInPlace(int[] originalShape, int[] resultShape, int[] originalStrides, int[] result)
        {
            for (int i = 0; i < resultShape.Length; i++)
            {
                result[i] = originalShape[i] == 1 ? 0 : originalStrides[i];
            }
        }

        private void ValidateTargetShape(int[] targetShape)
        {
            try
            {
                Metrics.StartTimer("ShapeValidation");

                if (targetShape == null)
                {
                    throw new BroadcastException(
                        "Target shape cannot be null",
                        shape,
                        Array.Empty<int>(),
                        null);
                }

                if (targetShape.Length == 0)
                {
                    throw new BroadcastException(
                        "Target shape cannot be empty",
                        shape,
                        targetShape,
                        null);
                }

                // Check for dimension compatibility
                if (shape.Length > targetShape.Length)
                {
                    throw new BroadcastException(
                        $"Cannot broadcast tensor of rank {shape.Length} to lower rank {targetShape.Length}",
                        shape,
                        targetShape,
                        null);
                }

                // Validate dimensions
                long totalSize = 1;
                for (int i = 0; i < targetShape.Length; i++)
                {
                    if (targetShape[i] < 0)
                    {
                        throw new BroadcastException(
                            $"Negative dimension at index {i}: {targetShape[i]}",
                            shape,
                            targetShape,
                            i);
                    }

                    try
                    {
                        checked { totalSize *= targetShape[i]; }
                    }
                    catch (OverflowException)
                    {
                        throw new BroadcastException(
                            "Target shape results in tensor too large to allocate",
                            shape,
                            targetShape,
                            i);
                    }
                }
            }
            finally
            {
                Metrics.StopTimer("ShapeValidation");
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void BroadcastShapes(ReadOnlySpan<int> shapeA, ReadOnlySpan<int> shapeB, Span<int> result)
        {
            for (int i = 0; i < shapeA.Length; i++)
            {
                int dimA = shapeA[i];
                int dimB = shapeB[i];

                if (dimA == 0 || dimB == 0)
                    result[i] = 0;
                else if (dimA == dimB || dimA == 1)
                    result[i] = dimB;
                else if (dimB == 1)
                    result[i] = dimA;
                else
                    ThrowBroadcastShapeException(shapeA.ToArray(), shapeB.ToArray(), i); // Still needs arrays for exception
            }
        }
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int[] BroadcastShapes(ReadOnlySpan<int> shapeA, ReadOnlySpan<int> shapeB)
        {
            int[] result = new int[shapeA.Length];
            BroadcastShapes(shapeA, shapeB, result);
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void GetBroadcastStrides(ReadOnlySpan<int> originalShape, ReadOnlySpan<int> resultShape, ReadOnlySpan<int> originalStrides, Span<int> result)
        {
            for (int i = 0; i < resultShape.Length; i++)
            {
                result[i] = originalShape[i] == 1 ? 0 : originalStrides[i];
            }
        }
        private static int[] GetBroadcastStrides(int[] originalShape, int[] resultShape, int[] originalStrides)
        {
            var broadcastStrides = new int[resultShape.Length];

            for (int i = 0; i < resultShape.Length; i++)
            {
                broadcastStrides[i] = originalShape[i] == 1 ? 0 : originalStrides[i];
            }

            return broadcastStrides;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void PadShape(ReadOnlySpan<int> shape, Span<int> target)
        {
            int offset = target.Length - shape.Length;
            target.Slice(0, offset).Fill(1);
            shape.CopyTo(target.Slice(offset));
        }

        private static int[] PadShape(int[] shape, int targetRank)
        {
            if (shape.Length >= targetRank)
                return shape;

            var padded = new int[targetRank];
            int offset = targetRank - shape.Length;

            // Fill leading dimensions with 1s
            Array.Fill(padded, 1, 0, offset);

            // Copy original dimensions
            Array.Copy(shape, 0, padded, offset, shape.Length);

            return padded;
        }

        private Tensor<T> CreateScalarBroadcast(int[] targetShape)
        {
            var newStrides = new int[targetShape.Length];  // All zeros for scalar broadcast
            return CreateView(targetShape, newStrides, targetShape.Aggregate(1, (a, b) => a * b), offset);
        }

        private static void ValidateBroadcastShapes(ReadOnlySpan<int> shapeA, ReadOnlySpan<int> shapeB)
        {
            if (shapeA.IsEmpty || shapeB.IsEmpty)
            {
                throw new ArgumentException("Shape arrays cannot be empty.");
            }

            if (shapeA.Length != shapeB.Length)
            {
                throw new ArgumentException(
                    $"Shapes must have equal rank after padding. Got {shapeA.Length} and {shapeB.Length}");
            }

            for (int i = 0; i < shapeA.Length; i++)
            {
                if (shapeA[i] < 0 || shapeB[i] < 0)
                {
                    throw new ArgumentException(
                        $"Negative dimensions not allowed. Found {shapeA[i]} or {shapeB[i]} at axis {i}");
                }

                if (shapeA[i] != shapeB[i] && shapeA[i] != 1 && shapeB[i] != 1)
                {
                    throw new InvalidOperationException(
                        $"Incompatible broadcast dimensions {shapeA[i]} and {shapeB[i]} at axis {i}. " +
                        "One dimension must be 1 or both must be equal.");
                }
            }
        }

        private BroadcastResult HandleSpecialCaseBroadcast(ReadOnlySpan<int> otherShape, ReadOnlySpan<int> otherStrides)
        {
            if (IsScalar)
            {
                // Scalar broadcasting - all strides are 0
                var zeroStrides = new int[otherShape.Length];
                return new BroadcastResult(otherShape.ToArray(), zeroStrides, otherStrides.ToArray());
            }

            throw new InvalidOperationException("Cannot broadcast empty tensor");
        }

        /// <summary>
        /// Reduces a broadcasted tensor back to an original operand shape by summing over
        /// broadcasted axes (including prepended leading axes). Used for backward passes.
        /// </summary>
        internal Tensor<T> ReduceToBroadcastShape(int[] originalShape)
        {
            if (originalShape == null) throw new ArgumentNullException(nameof(originalShape));
            if (ShapeArraysEqual(this.shape, originalShape)) return this;

            var grad = this;
            int rankDiff = grad.shape.Length - originalShape.Length;
            if (rankDiff < 0)
                throw new InvalidOperationException($"Cannot reduce gradient rank {grad.shape.Length} to larger original rank {originalShape.Length}.");

            // Sum leading dimensions that were prepended during broadcasting.
            for (int i = 0; i < rankDiff; i++)
                grad = grad.Sum(0, keepDims: false);

            // Sum axes that were broadcast from size 1 to size N.
            for (int i = 0; i < originalShape.Length; i++)
            {
                if (originalShape[i] == 1 && grad.shape[i] != 1)
                    grad = grad.Sum(i, keepDims: true);
                else if (originalShape[i] != grad.shape[i])
                    throw new InvalidOperationException($"Cannot reduce shape [{string.Join(",", grad.shape)}] to original shape [{string.Join(",", originalShape)}].");
            }

            if (!ShapeArraysEqual(grad.shape, originalShape))
                grad = grad.Reshape(originalShape);

            return grad;
        }

        private static bool ShapeArraysEqual(int[] a, int[] b)
        {
            if (ReferenceEquals(a, b)) return true;
            if (a.Length != b.Length) return false;
            for (int i = 0; i < a.Length; i++)
                if (a[i] != b[i]) return false;
            return true;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ThrowBroadcastShapeException(int[] shapeA, int[] shapeB, int dimension)
        {
            throw new InvalidOperationException(
                $"Cannot broadcast shapes [{string.Join(",", shapeA)}] and [{string.Join(",", shapeB)}] " +
                $"at dimension {dimension}");
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ThrowEmptyTensorBroadcastException()
        {
            throw new InvalidOperationException("Cannot broadcast empty tensor");
        }

        public BroadcastingMetricsSnapshot GetBroadcastingMetrics()
        {
            return Metrics.GetSnapshot();
        }
    }
}
