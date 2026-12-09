using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System;
using System.Numerics;

namespace HyperMath.src.Core.LossFunctions
{
    /// <summary>
    /// Implements Cross Entropy Loss function for neural networks.
    /// Supports both softmax-cross-entropy (from logits) and direct cross-entropy computation.
    /// </summary>
    public class CrossEntropyLoss<T> : ILossFunction<T>, IDisposable
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>,
                ITrigonometricFunctions<T>, ILogarithmicFunctions<T>,
                IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly ILogger _logger;
        private readonly int _axis;
        private readonly T _epsilon;

        // Cache tensors to avoid repeated allocations
        private Tensor<T>? _probabilities;
        private Tensor<T>? _logProbabilities;
        private Tensor<T>? _perSampleLoss;

        /// <summary>
        /// Initializes a new instance of CrossEntropyLoss.
        /// </summary>
        /// <param name="axis">The axis along which to compute softmax and loss (default: -1 for last axis)</param>
        /// <param name="logger">Optional logger for debugging and monitoring</param>
        public CrossEntropyLoss(int axis = -1, ILogger<CrossEntropyLoss<T>>? logger = null)
        {
            _axis = axis; // normalized per-tensor when rank is known
            _logger = logger ?? NullLogger<CrossEntropyLoss<T>>.Instance;
            _epsilon = T.CreateChecked(1e-7); // Smaller epsilon for better numerical stability
        }

        public T ComputeLoss(Tensor<T> predictions, Tensor<T> target, bool fromLogits = true)
        {
            ValidateInputs(predictions, target);

            int batchSize = predictions.ShapeUnsafeRef[0];
            int axis = _axis < 0 ? predictions.Rank + _axis : _axis;
            if (axis < 0 || axis >= predictions.Rank) throw new ArgumentOutOfRangeException(nameof(axis), "Axis is out of range.");
            int featureShape = predictions.ShapeUnsafeRef[axis];

            try
            {
                // Fused fast path: 2D contiguous, axis=last.
                if (predictions.Rank == 2 && target.Rank == 2 && predictions.IsContiguous() && target.IsContiguous() && axis == 1)
                {
                    int batch = predictions.ShapeUnsafeRef[0];
                    int classes = predictions.ShapeUnsafeRef[1];
                    var pTensor = new Tensor<T>(predictions.Shape);
                    var pSpan = predictions.storage.Span;
                    var tSpan = target.storage.Span;
                    var oSpan = pTensor.storage.Span;
                    int po = predictions.offset;
                    int to = target.offset;
                    T sumLoss = T.Zero;

                    for (int r = 0; r < batch; r++)
                    {
                        int rowP = po + r * classes;
                        int rowT = to + r * classes;
                        if (fromLogits)
                        {
                            T max = pSpan[rowP];
                            for (int c = 1; c < classes; c++) { T v = pSpan[rowP + c]; if (v > max) max = v; }
                            T sumExp = T.Zero;
                            for (int c = 0; c < classes; c++) { T e = T.Exp(pSpan[rowP + c] - max); oSpan[r * classes + c] = e; sumExp += e; }
                            T invSum = T.One / sumExp;
                            for (int c = 0; c < classes; c++)
                            {
                                T prob = oSpan[r * classes + c] * invSum;
                                if (prob < _epsilon) prob = _epsilon;
                                else if (prob > T.One - _epsilon) prob = T.One - _epsilon;
                                oSpan[r * classes + c] = prob;
                            }
                        }
                        else
                        {
                            for (int c = 0; c < classes; c++)
                            {
                                T prob = pSpan[rowP + c];
                                if (prob < _epsilon) prob = _epsilon;
                                else if (prob > T.One - _epsilon) prob = T.One - _epsilon;
                                oSpan[r * classes + c] = prob;
                            }
                        }

                        T rowLoss = T.Zero;
                        for (int c = 0; c < classes; c++) rowLoss += tSpan[rowT + c] * T.Log(oSpan[r * classes + c]);
                        sumLoss += -rowLoss;
                    }

                    _probabilities = pTensor;
                    _logProbabilities = null;
                    _perSampleLoss = null;
                    T meanLossFast = sumLoss / T.CreateChecked(batch);
                    LogComputations(predictions, target, meanLossFast, featureShape, batchSize);
                    return meanLossFast;
                }
                // Compute or reuse probabilities
                if (fromLogits)
                {
                    _probabilities = ComputeSoftmax(predictions);
                }
                else
                {
                    _probabilities = predictions.CloneAsTensor();
                }

                // Clip probabilities for numerical stability
                _probabilities.ClipInPlace(_epsilon, T.One - _epsilon);

                // Compute log probabilities
                _logProbabilities = _probabilities.Log();

                // Compute per-sample loss efficiently
                _perSampleLoss = target.Multiply(_logProbabilities)
                                     .Negate()
                                     .Sum(axis: axis);

                // Compute mean loss
                T meanLoss = _perSampleLoss.Sum() / T.CreateChecked(batchSize);

                LogComputations(predictions, target, meanLoss, featureShape, batchSize);

                return meanLoss;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error computing cross entropy loss");
                throw;
            }
        }

        public Tensor<T> ComputeGradient(Tensor<T> predicted, Tensor<T> target, bool fromLogits = true)
        {
            ValidateInputs(predicted, target);

            try
            {
                if (_probabilities == null)
                {
                    throw new InvalidOperationException("ComputeLoss must be called before ComputeGradient");
                }

                int batchSize = predicted.ShapeUnsafeRef[0];
                T batchSizeFactor = T.One / T.CreateChecked(batchSize);

                Tensor<T> gradient;
                if (fromLogits)
                {
                    // Softmax+CE gradient w.r.t. logits: (p - y) / batch_size
                    gradient = _probabilities.Subtract(target).MultiplyScalar(batchSizeFactor);
                }
                else
                {
                    // CE gradient w.r.t. probabilities: -(y / p) / batch_size
                    gradient = target.Divide(_probabilities).Negate().MultiplyScalar(batchSizeFactor);
                }

                LogGradientComputation(predicted, target, gradient);
                return gradient;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error computing gradient");
                throw;
            }
        }

        private Tensor<T> ComputeSoftmax(Tensor<T> logits)
        {
            // Compute softmax with improved numerical stability
            int axis = _axis < 0 ? logits.Rank + _axis : _axis;
            if (axis < 0 || axis >= logits.Rank)
                throw new ArgumentOutOfRangeException(nameof(axis), "Axis is out of range.");

            var maxLogits = logits.Max(axis: axis, keepDims: true);
            var shiftedLogits = logits.Subtract(maxLogits);
            var expLogits = shiftedLogits.Exp();
            var sumExp = expLogits.Sum(axis: axis, keepDims: true);

            return expLogits.Divide(sumExp);
        }

        private void ValidateInputs(Tensor<T> predictions, Tensor<T> target)
        {
            if (predictions == null || target == null)
                throw new ArgumentNullException(predictions == null ? nameof(predictions) : nameof(target));

            if (!predictions.ShapeReadOnlySpan.SequenceEqual(target.ShapeReadOnlySpan))
                throw new ArgumentException($"Shape mismatch: predictions {predictions.GetShapeString()} vs target {target.GetShapeString()}");
        }

        private void LogComputations(Tensor<T> predictions, Tensor<T> target, T meanLoss, int featureShape, int batchSize)
        {
            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Loss computation completed - Shapes: Predictions: [{PredictionsShape}], Target: [{TargetShape}], Loss: {Loss}",
                    predictions.GetShapeString(), target.GetShapeString(), meanLoss);
            }

            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Detailed computation values - Predictions: [{Predictions}], Probabilities: [{Probabilities}], LogProbs: [{LogProbs}], Target: [{Target}], PerSampleLoss: [{PerSampleLoss}], MeanLoss: {MeanLoss}",
                    predictions.GetSampleData(featureShape),
                    _probabilities?.GetSampleData(featureShape),
                    _logProbabilities?.GetSampleData(featureShape),
                    target.GetSampleData(featureShape),
                    _perSampleLoss?.GetSampleData(batchSize),
                    meanLoss);
            }
        }

        private void LogGradientComputation(Tensor<T> predicted, Tensor<T> target, Tensor<T> gradient)
        {
            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Gradient computation completed - Shapes: Predicted: [{PredictedShape}], Target: [{TargetShape}], Gradient: [{GradientShape}]",
                    predicted.GetShapeString(), target.GetShapeString(), gradient.GetShapeString());
            }
        }

        public void Dispose()
        {
            _probabilities = null;
            _logProbabilities = null;
            _perSampleLoss = null;
        }
    }
}



