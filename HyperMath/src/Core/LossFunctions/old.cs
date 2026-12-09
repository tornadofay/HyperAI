using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace HyperMath.src.Core.LossFunctions
{
    //public class CrossEntropyLoss<T> : ILossFunction<T>
    //        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    //{

    //    private readonly ILogger _logger;
    //    private Tensor<T> _probabilities;
    //    private Tensor<T> _targets;
    //    private readonly T _epsilon;

    //    private int _axis;

    //    public CrossEntropyLoss(int axis = -1, ILogger<CrossEntropyLoss<T>>? logger = null)
    //    {
    //        _axis = axis;
    //        _logger = logger ?? NullLogger<CrossEntropyLoss<T>>.Instance;
    //        _epsilon = T.CreateChecked(1e-12);
    //    }

    //    public T ComputeLoss(Tensor<T> predictions, Tensor<T> target, bool fromLogits = true)
    //    {
    //        //int batchSize = predictions.ShapeUnsafeRef[0];
    //        //_targets = target;
    //        //_probabilities = predictions.CloneAsTensor();


    //        //// Compute log-sum-exp for numerical stability
    //        //var logSumExp = predictions.LogSumExp(axis: _axis, keepDims: true);

    //        //// Compute log probabilities
    //        //var logProbabilities = predictions.Subtract(logSumExp);//.Clamp(_epsilon, T.PositiveInfinity);

    //        //// Compute element-wise product and sum over all elements
    //        //var product = target.Multiply(logProbabilities);
    //        //// Sum over the class dimension (axis=_axis) to get per-sample losses
    //        //var perSampleLoss = product.Sum(axis: _axis).Negate(); // Shape: [batchSize]
    //        //var lossSum = perSampleLoss.Sum();

    //        //// Negate the loss
    //        //// var loss = lossSum;

    //        //// Return mean loss
    //        //var meanLoss = lossSum / T.CreateChecked(batchSize);



    //        int batchSize = predictions.ShapeUnsafeRef[0];
    //        int featureShape = predictions.ShapeUnsafeRef[_axis];
    //        _targets = target;

    //        if (fromLogits)
    //        {
    //            // Compute probabilities using softmax
    //            _probabilities = Softmax(predictions);
    //        }
    //        else
    //        {
    //            _probabilities = predictions.CloneAsTensor();
    //        }

    //        // Clip probabilities
    //        _probabilities = _probabilities.Clip(_epsilon, T.One - _epsilon);

    //        // Compute log probabilities
    //        var logProbabilities = _probabilities.Log();

    //        // Compute per-sample loss
    //        var perSampleLoss = target.Multiply(logProbabilities).Negate().Sum(axis: _axis); // Shape: [batchSize]

    //        // Compute mean loss
    //        var lossSum = perSampleLoss.Sum();
    //        var meanLoss = lossSum / T.CreateChecked(batchSize);



    //        if (_logger.IsEnabled(LogLevel.Debug))
    //        {
    //            _logger.LogDebug("Compute Loss completed with Predictions Shape: [{PredictionsShape}], Target Shape: [{TargetShape}], Mean Loss: [{MeanLoss}]",
    //             _probabilities.GetShapeString(), _targets.GetShapeString(), meanLoss);
    //        }
    //        if (_logger.IsEnabled(LogLevel.Trace))
    //        {
    //            _logger.LogTrace("Compute Loss Details: Predictions Sample: [{PredictionsSample}], Probabilities Sample: [{ProbabilitiesSample}], Log Probabilities Sample: [{LogProbabilitiesSample}], Target Sample: [{TargetSample}], Per-Sample Loss: [{PerSampleLossSample}], Loss Sum: [{LossSum}], Mean Loss: [{MeanLoss}]",
    //            predictions.GetSampleData(featureShape), _probabilities.GetSampleData(featureShape), logProbabilities.GetSampleData(featureShape), _targets.GetSampleData(featureShape),
    //            perSampleLoss.GetSampleData(batchSize), lossSum, meanLoss);

    //            //_logger.LogTrace("Compute Loss completed with Predictions Sample: [{PredictionsSample}], Probabilities Sample: [{ProbabilitiesSample}], Log Probabilities Sample: [{LogProbabilitiesSample}], " +
    //            //    "Per-Sample Loss: [{perSampleLoss}], " +
    //            //    "Log Probabilities: [{logProbabilities}], Loss Sum: [{lossSum}], Mean Loss: [{meanLoss}]",
    //            //    predictions.GetSampleData(), target.GetSampleData(), perSampleLoss.GetSampleData(), logProbabilities.GetSampleData(), 
    //            //    lossSum, meanLoss);
    //        }

    //        return meanLoss;
    //    }

    //    private Tensor<T> Softmax(Tensor<T> logits)
    //    {
    //        var maxes = logits.Max(axis: _axis, keepDims: true);
    //        var shifted = logits.Subtract(maxes);
    //        var exps = shifted.Exp();
    //        var sums = exps.Sum(axis: _axis, keepDims: true);
    //        var softmax = exps.Divide(sums);
    //        return softmax;
    //    }

    //    public Tensor<T> ComputeGradient(Tensor<T> predicted, Tensor<T> target)
    //    {
    //        //int batchSize = predicted.ShapeUnsafeRef[0];
    //        //var softmax = predicted.Softmax(axis: -1);
    //        //var grad = predicted.Subtract(target).DivideScalar(T.CreateChecked(batchSize));


    //        int batchSize = _probabilities.ShapeUnsafeRef[0];
    //        int featureShape = predicted.ShapeUnsafeRef[_axis];

    //        var grad = _probabilities.Subtract(_targets);//.DivideScalar(T.CreateChecked(batchSize));

    //        if (_logger.IsEnabled(LogLevel.Debug))
    //        {
    //            _logger.LogDebug("Compute Gradient completed with Predictions Shape: [{PredictionsShape}], Target Shape: [{TargetShape}], Gradient Shape: [{grad}]",
    //                predicted.GetShapeString(), target.GetShapeString(), grad.GetShapeString());
    //        }
    //        if (_logger.IsEnabled(LogLevel.Trace))
    //        {
    //            _logger.LogTrace("Compute Gradient Input Sample Values: {inputSample}, Gradient Output Sample Values: [{gradOutputSample}], Gradient Sample Values: [{grad}]",
    //                predicted.GetSampleData(featureShape), target.GetSampleData(featureShape), grad.GetSampleData(featureShape));
    //        }
    //        return grad;
    //    }

    //    //static int ArgMax(Tensor<T> tensor)
    //    //{
    //    //    int argMax = 0;
    //    //    T max = tensor[0];
    //    //    for (int i = 1; i < tensor.TotalSize; i++)
    //    //    {
    //    //        if (tensor[i] > max)
    //    //        {
    //    //            max = tensor[i];
    //    //            argMax = i;
    //    //        }
    //    //    }
    //    //    return argMax;
    //    //}

    //    //public T ComputeLoss(Tensor<T> logits, Tensor<T> target)
    //    //{
    //    //    // Assume target is one-hot encoded

    //    //    int batchSize = logits.ShapeUnsafeRef[0];
    //    //    int numClasses = logits.ShapeUnsafeRef[1];
    //    //    T epsilon = T.CreateChecked(1e-12);

    //    //    T loss = T.Zero;

    //    //    for (int i = 0; i < batchSize; i++)
    //    //    {
    //    //        var targetVector = target.Slice(i, 1).Squeeze(axis: 0);
    //    //        int targetClass = ArgMax(targetVector);

    //    //        // Numerically stable log-softmax
    //    //        T maxLogit = logits.Slice(i, 1).Squeeze(axis: 0).Data.Max();
    //    //        T logSumExp = T.Zero;

    //    //        for (int j = 0; j < numClasses; j++)
    //    //        {
    //    //            logSumExp += T.Exp(logits[i, j] - maxLogit);
    //    //        }
    //    //        logSumExp = maxLogit + T.Log(logSumExp + epsilon);

    //    //        loss += logSumExp - logits[i, targetClass];
    //    //    }

    //    //    return loss / T.CreateChecked(batchSize);
    //    //}

    //    //public Tensor<T> ComputeGradient(Tensor<T> logits, Tensor<T> target)
    //    //{
    //    //    // Gradient is softmax(logits) - target

    //    //    int batchSize = logits.ShapeUnsafeRef[0];
    //    //    int numClasses = logits.ShapeUnsafeRef[1];
    //    //    T epsilon = T.CreateChecked(1e-12);

    //    //    var gradLogits = new Tensor<T>(batchSize, numClasses);

    //    //    for (int i = 0; i < batchSize; i++)
    //    //    {
    //    //        // Compute softmax probabilities
    //    //        var logitsVector = logits.Slice(i, 1).Squeeze(axis: 0);
    //    //        T maxLogit = logitsVector.Data.Max();
    //    //        T sumExp = T.Zero;

    //    //        var expLogits = new T[numClasses];

    //    //        for (int j = 0; j < numClasses; j++)
    //    //        {
    //    //            expLogits[j] = T.Exp(logits[i, j] - maxLogit);
    //    //            sumExp += expLogits[j];
    //    //        }

    //    //        for (int j = 0; j < numClasses; j++)
    //    //        {
    //    //            T probability = expLogits[j] / (sumExp + epsilon);
    //    //           // if (T.IsNaN(probability) || T.IsInfinity(probability))
    //    //                //throw new InvalidOperationException("NaN or Infinity detected in probability computation.");
    //    //            gradLogits[i, j] = (probability - target[i, j]) / T.CreateChecked(batchSize);
    //    //        }
    //    //    }

    //    //    return gradLogits;
    //    //}

    //}
}
