using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Logging;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;

namespace HyperMath.src.Core.LossFunctions
{
    /// <summary>
    /// Implements Categorical Cross Entropy Loss function specifically designed for multi-class classification.
    /// Optimized for numerical stability and memory efficiency with optional label smoothing.
    /// </summary>
    public class CategoricalCrossEntropyLoss<T> : ILossFunction<T>, IDisposable
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>,
                ITrigonometricFunctions<T>, ILogarithmicFunctions<T>,
                IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly ILogger _logger;
        private readonly int _axis;
        private readonly T _epsilon;
        private readonly T _labelSmoothingFactor;
        private readonly bool _useLabelSmoothing;

        // Cached tensors for memory efficiency
        private Tensor<T>? _smoothedTargets;
        private Tensor<T>? _probabilities;
        private Tensor<T>? _logProbabilities;
        private Tensor<T>? _perSampleLoss;

        /// <summary>
        /// Initializes a new instance of CategoricalCrossEntropyLoss.
        /// </summary>
        /// <param name="axis">The axis along which to compute softmax and loss (default: -1)</param>
        /// <param name="labelSmoothing">Label smoothing factor (0 to disable, range: 0-1)</param>
        /// <param name="logger">Optional logger for debugging and monitoring</param>
        public CategoricalCrossEntropyLoss(
            int axis = -1,
            double labelSmoothing = 0.0,
            ILogger? logger = null)
        {
            _axis = axis; // normalized per tensor when rank is known
            _logger = logger ?? NullLogger.Instance;
            _epsilon = T.CreateChecked(1e-7);
            _labelSmoothingFactor = T.CreateChecked(labelSmoothing);
            _useLabelSmoothing = labelSmoothing > 0;

            ValidateLabelSmoothing(labelSmoothing);
        }

        public T ComputeLoss(Tensor<T> predictions, Tensor<T> target, bool fromLogits = true)
        {
            ValidateInputs(predictions, target);

            try
            {
                // Fused fast path: 2D logits/probs, axis=last, no label smoothing.
                if (!_useLabelSmoothing && predictions.Rank == 2 && target.Rank == 2 && predictions.IsContiguous() && target.IsContiguous())
                {
                    int fusedAxis = _axis < 0 ? predictions.Rank + _axis : _axis;
                    if (fusedAxis == 1)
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
                            for (int c = 0; c < classes; c++)
                                rowLoss += tSpan[rowT + c] * T.Log(oSpan[r * classes + c]);
                            sumLoss += -rowLoss;
                        }

                        _probabilities = pTensor;
                        _logProbabilities = null;
                        _perSampleLoss = null;
                        T meanLossFast = sumLoss / T.CreateChecked(batch);
                        LogComputations(predictions, target, meanLossFast);
                        return meanLossFast;
                    }
                }
                int batchSize = predictions.ShapeUnsafeRef[0];
                int axis = _axis < 0 ? predictions.Rank + _axis : _axis;
                if (axis < 0 || axis >= predictions.Rank) throw new ArgumentOutOfRangeException(nameof(axis), "Axis is out of range.");
                int numClasses = predictions.ShapeUnsafeRef[axis];

                // Apply softmax if inputs are logits
                if (fromLogits)
                {
                    _probabilities = ComputeSoftmax(predictions);
                }
                else
                {
                    _probabilities = predictions.CloneAsTensor();
                }

                // Apply label smoothing if enabled
                Tensor<T> processedTargets = _useLabelSmoothing
                    ? ApplyLabelSmoothing(target, numClasses)
                    : target;

                // Clip probabilities and compute log
                _probabilities.ClipInPlace(_epsilon, T.One - _epsilon);
                _logProbabilities = _probabilities.Log();

                // Compute per-sample loss with vectorized operations
                _perSampleLoss = processedTargets.Multiply(_logProbabilities)
                                               .Negate()
                                               .Sum(axis: axis);

                // Compute mean loss
                T meanLoss = _perSampleLoss.Sum() / T.CreateChecked(batchSize);

                LogComputations(predictions, target, meanLoss);
                return meanLoss;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error computing categorical cross entropy loss");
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

                // Handle label smoothing in gradient computation
                Tensor<T> processedTarget = _useLabelSmoothing
                    ? _smoothedTargets ?? throw new InvalidOperationException("Smoothed targets not found")
                    : target;

                int batchSize = predicted.ShapeUnsafeRef[0];
                T batchSizeFactor = T.One / T.CreateChecked(batchSize);

                Tensor<T> gradient;
                if (fromLogits)
                {
                    // Softmax+CE gradient w.r.t. logits: (p - y) / batch_size
                    gradient = _probabilities.Subtract(processedTarget)
                                             .MultiplyScalar(batchSizeFactor);
                }
                else
                {
                    // CE gradient w.r.t. probabilities: -(y / p) / batch_size
                    gradient = processedTarget.Divide(_probabilities)
                                              .Negate()
                                              .MultiplyScalar(batchSizeFactor);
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

        private Tensor<T> ApplyLabelSmoothing(Tensor<T> target, int numClasses)
        {
            T smoothValue = _labelSmoothingFactor / T.CreateChecked(numClasses);
            T retain = T.One - _labelSmoothingFactor;

            // Compute smoothed targets: y' = y * (1 - ?) + ?/K
            _smoothedTargets = target.MultiplyScalar(retain).AddScalar(smoothValue);
            return _smoothedTargets;
        }

        private Tensor<T> ComputeSoftmax(Tensor<T> logits)
        {
            // Numerically stable softmax implementation
            int axis = _axis < 0 ? logits.Rank + _axis : _axis;
            if (axis < 0 || axis >= logits.Rank) throw new ArgumentOutOfRangeException(nameof(axis), "Axis is out of range.");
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

        private static void ValidateLabelSmoothing(double labelSmoothing)
        {
            if (labelSmoothing < 0 || labelSmoothing >= 1)
            {
                throw new ArgumentOutOfRangeException(nameof(labelSmoothing),
                    "Label smoothing factor must be in range [0, 1)");
            }
        }

        private void LogComputations(Tensor<T> predictions, Tensor<T> target, T meanLoss)
        {
            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Categorical Cross Entropy computation completed - " +
                    "Shapes: Predictions: [{PredictionsShape}], Target: [{TargetShape}], " +
                    "Loss: {Loss}, Label Smoothing: {LabelSmoothing}",
                    predictions.GetShapeString(),
                    target.GetShapeString(),
                    meanLoss,
                    _useLabelSmoothing ? _labelSmoothingFactor.ToString() : "disabled");
            }
        }

        private void LogGradientComputation(Tensor<T> predicted, Tensor<T> target, Tensor<T> gradient)
        {
            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Gradient computation completed - " +
                    "Shapes: Predicted: [{PredictedShape}], Target: [{TargetShape}], " +
                    "Gradient: [{GradientShape}]",
                    predicted.GetShapeString(),
                    target.GetShapeString(),
                    gradient.GetShapeString());
            }
        }

        public void Dispose()
        {
            _smoothedTargets = null;
            _probabilities = null;
            _logProbabilities = null;
            _perSampleLoss = null;
        }
    }
}




