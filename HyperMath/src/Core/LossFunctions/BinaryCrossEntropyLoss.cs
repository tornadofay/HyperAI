using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.LossFunctions
{
    /// <summary>
    /// Implements Binary Cross Entropy loss function with support for numerical stability,
    /// logits, and class weights.
    /// </summary>
    public class BinaryCrossEntropyLoss<T> : ILossFunction<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>,
                ITrigonometricFunctions<T>, ILogarithmicFunctions<T>,
                IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly ILogger _logger;
        private readonly T _epsilon;
        private readonly T _posWeight; // Weight for positive class (y=1)
        private readonly T _negWeight; // Weight for negative class (y=0)
        private readonly SigmoidActivation<T> _sigmoidActivation;

        /// <summary>
        /// Initializes a new instance of BinaryCrossEntropyLoss with class weights.
        /// </summary>
        /// <param name="logger">Optional logger instance</param>
        /// <param name="epsilon">Small constant for numerical stability (default: 1e-7)</param>
        /// <param name="posClassWeight">Weight for positive class (y=1)</param>
        /// <param name="negClassWeight">Weight for negative class (y=0)</param>
        public BinaryCrossEntropyLoss(
            ILogger<BinaryCrossEntropyLoss<T>>? logger = null,
            float epsilon = 1e-7f,
            float posClassWeight = 1.0f,
            float negClassWeight = 1.0f)
        {
            _logger = logger ?? NullLogger<BinaryCrossEntropyLoss<T>>.Instance;
            _epsilon = T.CreateChecked(epsilon);
            _posWeight = T.CreateChecked(posClassWeight);
            _negWeight = T.CreateChecked(negClassWeight);
            _sigmoidActivation = new SigmoidActivation<T>(logger as ILogger<SigmoidActivation<T>>);
        }

        /// <summary>
        /// Computes weighted binary cross entropy loss. Normalized by total elements (standard mean).
        /// </summary>
        public T ComputeLoss(Tensor<T> predictions, Tensor<T> targets, bool fromLogits = true)
        {
            ValidateInputs(predictions, targets);

            if (predictions.IsContiguous() && targets.IsContiguous())
            {
                var pSpan = predictions.storage.Span;
                var tSpan = targets.storage.Span;
                int po = predictions.offset;
                int to = targets.offset;
                int n = predictions.TotalSize;
                T sum = T.Zero;
                T one = T.One;
                T eps = _epsilon;
                T oneMinusEps = one - eps;

                for (int i = 0; i < n; i++)
                {
                    T y = tSpan[to + i];
                    T p = pSpan[po + i];
                    if (fromLogits)
                        p = one / (one + T.Exp(-p));
                    if (p < eps) p = eps;
                    else if (p > oneMinusEps) p = oneMinusEps;

                    T pos = _posWeight * y * T.Log(p);
                    T neg = _negWeight * (one - y) * T.Log(one - p);
                    sum += -(pos + neg);
                }

                var loss = sum / T.CreateChecked(n);
                LogComputations(predictions, targets, predictions, loss);
                return loss;
            }

            var processedPredictions = fromLogits
                ? ClipPredictions(ApplySigmoid(predictions))
                : ClipPredictions(predictions);

            var logPredictions = processedPredictions.Log();
            var logOneMinusPredictions = processedPredictions.OneSubtract().Log();
            var positiveWeights = targets.MultiplyScalar(_posWeight);
            var negativeWeights = targets.OneSubtract().MultiplyScalar(_negWeight);
            var positiveTerm = positiveWeights.Multiply(logPredictions);
            var negativeTerm = negativeWeights.Multiply(logOneMinusPredictions);
            var lossTensor = positiveTerm.Add(negativeTerm).MultiplyScalar(-T.One);
            var normalizer = T.CreateChecked(predictions.TotalSize);
            var lossFallback = lossTensor.Sum() / normalizer;
            LogComputations(predictions, targets, processedPredictions, lossFallback);
            return lossFallback;
        }

        /// <summary>
        /// Computes gradient with respect to predictions. Must use same fromLogits mode as ComputeLoss.
        /// </summary>
        public Tensor<T> ComputeGradient(Tensor<T> predictions, Tensor<T> targets)
        {
            return ComputeGradient(predictions, targets, fromLogits: true);
        }

        /// <summary>
        /// Computes gradient. For logits: dL/dz = (p*(w_neg*(1-y)+w_pos*y) - w_pos*y)/N.
        /// For probabilities: dL/dp = (-w_pos*y/p + w_neg*(1-y)/(1-p))/N.
        /// Normalized by total elements.
        /// </summary>
        public Tensor<T> ComputeGradient(Tensor<T> predictions, Tensor<T> targets, bool fromLogits = true)
        {
            ValidateInputs(predictions, targets);

            if (predictions.IsContiguous() && targets.IsContiguous())
            {
                var gradTensor = new Tensor<T>((int[])predictions.Shape.Clone());
                var pSpan = predictions.storage.Span;
                var tSpan = targets.storage.Span;
                var gSpan = gradTensor.storage.Span;
                int po = predictions.offset;
                int to = targets.offset;
                int n = predictions.TotalSize;
                T one = T.One;
                T eps = _epsilon;
                T oneMinusEps = one - eps;
                T invN = one / T.CreateChecked(n);

                for (int i = 0; i < n; i++)
                {
                    T y = tSpan[to + i];
                    T p = pSpan[po + i];
                    if (fromLogits)
                    {
                        p = one / (one + T.Exp(-p));
                        // d/dz = (p*(w_neg*(1-y) + w_pos*y) - w_pos*y) / N
                        T scale = _negWeight * (one - y) + _posWeight * y;
                        gSpan[i] = (p * scale - _posWeight * y) * invN;
                    }
                    else
                    {
                        if (p < eps) p = eps;
                        else if (p > oneMinusEps) p = oneMinusEps;
                        // d/dp = (-w_pos*y/p + w_neg*(1-y)/(1-p)) / N
                        T posTerm = (_posWeight * y) / p;
                        T negTerm = (_negWeight * (one - y)) / (one - p);
                        gSpan[i] = (negTerm - posTerm) * invN;
                    }
                }

                LogGradientComputation(predictions, targets, gradTensor);
                return gradTensor;
            }

            var normalizer = T.CreateChecked(predictions.TotalSize);
            Tensor<T> grad;
            if (fromLogits)
            {
                var p = ApplySigmoid(predictions);
                var yWeighted = targets.MultiplyScalar(_posWeight);
                var oneMinusYWeighted = targets.OneSubtract().MultiplyScalar(_negWeight);
                var scale = oneMinusYWeighted.Add(yWeighted);
                grad = p.Multiply(scale).Subtract(yWeighted).DivideScalar(normalizer);
            }
            else
            {
                var clippedPreds = ClipPredictions(predictions);
                var oneMinusPreds = clippedPreds.OneSubtract();
                var positiveTerm = targets.MultiplyScalar(_posWeight).Divide(clippedPreds);
                var negativeTerm = targets.OneSubtract().MultiplyScalar(_negWeight).Divide(oneMinusPreds);
                grad = negativeTerm.Subtract(positiveTerm).DivideScalar(normalizer);
            }

            LogGradientComputation(predictions, targets, grad);
            return grad;
        }

        private Tensor<T> ClipPredictions(Tensor<T> predictions)
        {
            var oneMinusEps = T.One - _epsilon;
            return predictions.Clip(_epsilon, oneMinusEps);
        }

        private Tensor<T> ApplySigmoid(Tensor<T> logits)
        {
            return _sigmoidActivation.Forward(logits);
        }

        private void ValidateInputs(Tensor<T> predictions, Tensor<T> targets)
        {
            if (!predictions.ShapeReadOnlySpan.SequenceEqual(targets.ShapeReadOnlySpan))
            {
                throw new ArgumentException(
                    $"Shape mismatch: predictions {predictions.GetShapeString()} vs " +
                    $"targets {targets.GetShapeString()}");
            }
        }

        private void LogComputations(Tensor<T> predictions, Tensor<T> targets, Tensor<T> processedPreds, T loss)  // Simplified parameters
        {
            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug(
                    "Loss computation completed - Shapes: predictions {PredShape}, " +
                    "targets {TargetShape}, Loss: {Loss}",
                    predictions.GetShapeString(), targets.GetShapeString(), loss);
            }

            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace(
                    "Detailed computation values - Predictions: {Preds}, Targets: {Targs}, " +
                    "Processed: {Processed}, Loss: {L}",
                    predictions.GetSampleData(), targets.GetSampleData(),
                    processedPreds.GetSampleData(), loss);
            }
        }

        private void LogGradientComputation(
            Tensor<T> predictions, Tensor<T> targets, Tensor<T> gradient)
        {
            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug(
                    "Gradient computation completed - Shapes: predictions {PredShape}, " +
                    "targets {TargetShape}, gradient {GradShape}",
                    predictions.GetShapeString(), targets.GetShapeString(),
                    gradient.GetShapeString());
            }

            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace(
                    "Gradient computation values - Predictions: {Preds}, " +
                    "Targets: {Targs}, Gradient: {Grad}",
                    predictions.GetSampleData(), targets.GetSampleData(),
                    gradient.GetSampleData());
            }
        }
    }

    //public class BinaryCrossEntropyLoss<T> : ILossFunction<T>
    //      where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    //{

    //    private readonly ILogger _logger;

    //    public BinaryCrossEntropyLoss(ILogger<BinaryCrossEntropyLoss<T>>? logger = null)
    //    {
    //        _logger = logger ?? NullLogger<BinaryCrossEntropyLoss<T>>.Instance;
    //    }


    //    //public T ComputeLoss(Tensor<T> predictions, Tensor<T> targets)
    //    //{
    //    //    const float epsilon = 1e-7f;
    //    //    var eps = T.CreateChecked(epsilon);
    //    //    var oneMinusEps = T.One - eps;

    //    //    // Ensure predictions are within [epsilon, 1 - epsilon]
    //    //    var clippedPredictions = predictions.Clip(eps, oneMinusEps);

    //    //    var logPredictions = clippedPredictions.Log();
    //    //    var logOneMinusPredictions = (clippedPredictions.Negate().AddScalar(T.One)).Log();

    //    //    var term1 = targets.Multiply(logPredictions);
    //    //    var term2 = (T.One - targets).Multiply(logOneMinusPredictions);

    //    //    var lossTensor = term1.Add(term2).MultiplyScalar(-T.One);
    //    //    var loss = lossTensor.Sum() / T.CreateChecked(predictions.ShapeUnsafeRef[0]);

    //    //    return loss;
    //    //}

    //    public T ComputeLoss(Tensor<T> predictions, Tensor<T> targets, bool fromLogits = true)
    //    {
    //        const float epsilon = 1e-7f;
    //        var eps = T.CreateChecked(epsilon);
    //        var oneMinusEps = T.One - eps;

    //        // Ensure predictions are within [epsilon, 1 - epsilon]
    //        var clippedPredictions = predictions.Clip(eps, oneMinusEps);

    //        var logPredictions = clippedPredictions.Log();
    //        var logOneMinusPredictions = clippedPredictions.OneSubtract().Log();

    //        var term1 = targets.Multiply(logPredictions);
    //        var term2 = targets.OneSubtract().Multiply(logOneMinusPredictions);

    //        var lossTensor = term1.Add(term2).MultiplyScalar(-T.One);
    //        var loss = lossTensor.Sum() / T.CreateChecked(predictions.ShapeUnsafeRef[0]);


    //        if (_logger.IsEnabled(LogLevel.Debug))
    //        {
    //            _logger.LogDebug("Compute Loss completed with Predictions Shape: [{PredictionsShape}], Target Shape: [{TargetShape}], Loss: [{loss}]",
    //                predictions.GetShapeString(), targets.GetShapeString(), loss);
    //        }
    //        if (_logger.IsEnabled(LogLevel.Trace))
    //        {
    //            _logger.LogTrace("Compute Loss completed with Predictions Sample: [{PredictionsSample}], Target Sample: [{TargetSample}], clipped Predictions Sample: [{clippedPredictions}], " +
    //                "log Predictions Sample: [{logPredictions}], log One MinusPredictions Sample: [{logProbabilities}], Term1 Sample: [{product}], Term2 Sample: [{lossSum}], lossTensor Sample: [{lossTensor}], Mean Loss: [{meanLoss}]",
    //                predictions.GetSampleData(), targets.GetSampleData(), clippedPredictions.GetSampleData(), logPredictions.GetSampleData(), logOneMinusPredictions.GetSampleData(),
    //                term1.GetSampleData(), term2.GetSampleData(), lossTensor.GetSampleData(), loss);
    //        }

    //        return loss;
    //    }


    //    //public Tensor<T> ComputeGradient(Tensor<T> predictions, Tensor<T> targets)
    //    //{
    //    //    const float epsilon = 1e-7f;
    //    //    var eps = T.CreateChecked(epsilon);
    //    //    var oneMinusEps = T.One - eps;

    //    //    // Ensure predictions are within [epsilon, 1 - epsilon]
    //    //    var clippedPredictions = predictions.Clip(eps, oneMinusEps);

    //    //    var grad = clippedPredictions.Subtract(targets).Divide(clippedPredictions.Multiply(clippedPredictions.OneSubtract()));
    //    //    grad = grad.DivideScalar(T.CreateChecked(predictions.ShapeUnsafeRef[0]));
    //    //    return grad;
    //    //}

    //    public Tensor<T> ComputeGradient(Tensor<T> predictions, Tensor<T> targets)
    //    {
    //        var grad = predictions.Subtract(targets).DivideScalar(T.CreateChecked(predictions.ShapeUnsafeRef[0]));

    //        if (_logger.IsEnabled(LogLevel.Debug))
    //        {
    //            _logger.LogDebug("Compute Gradient completed with Predictions Shape: [{PredictionsShape}], Target Shape: [{TargetShape}], Gradient Shape: [{grad}]",
    //                predictions.GetShapeString(), targets.GetShapeString(), grad.GetShapeString());
    //        }
    //        if (_logger.IsEnabled(LogLevel.Trace))
    //        {
    //            _logger.LogTrace("Compute Gradient Input Sample Values: {inputSample}, Gradient Output Sample Values: [{gradOutputSample}], Gradient Sample Values: [{grad}]",
    //                predictions.GetSampleData(), targets.GetSampleData(), grad.GetSampleData());
    //        }
    //        return grad;
    //    }
    //}
}
