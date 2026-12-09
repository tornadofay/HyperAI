using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.LossFunctions
{
    public class MeanSquaredError<T> : ILossFunction<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {

        private readonly ILogger _logger;

        public MeanSquaredError(ILogger<MeanSquaredError<T>>? logger = null)
        {
            _logger = logger ?? NullLogger<MeanSquaredError<T>>.Instance;
        }
        

        public T ComputeLoss(Tensor<T> predicted, Tensor<T> target, bool fromLogits = true)
        {
            var diff = predicted.Subtract(target);
            var squaredDiff = diff.Multiply(diff);
            var mean = squaredDiff.Mean();
            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Compute Loss completed with Predictions Shape: [{PredictionsShape}], Target Shape: [{TargetShape}], Difference Shape: [{diff}], Square Difference Shape:[{squaredDiff}], Mean Loss: [{meanLoss}]",
                    predicted.GetShapeString(), target.GetShapeString(), diff.GetShapeString(), squaredDiff.GetShapeString(), mean);
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Compute Loss completed with Predictions Sample: [{PredictionsSample}], Target Sample: [{TargetSample}], Difference Sample: [{perSampleLoss}], " +
                    "Square Difference Sample: [{squaredDiff}], Mean Loss: [{meanLoss}]",
                    predicted.GetSampleData(), target.GetSampleData(), diff.GetSampleData(), squaredDiff.GetSampleData(), mean);
            }
            return mean;
        }

        public Tensor<T> ComputeGradient(Tensor<T> predicted, Tensor<T> target, bool fromLogits = true)
        {
            var diff = predicted.Subtract(target);
            // Use broadcasted element count (matches ComputeLoss denominator).
            T scale = T.CreateChecked(2) / T.CreateChecked(diff.TotalSize);
            var grad = diff.MultiplyScalar(scale);
            grad = grad.ReduceToBroadcastShape(predicted.Shape);
            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Compute Gradient completed with Predictions Shape: [{PredictionsShape}], Target Shape: [{TargetShape}], Gradient Shape: [{grad}]",
                    predicted.GetShapeString(), target.GetShapeString(), grad.GetShapeString());
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Compute Gradient Input Sample Values: {inputSample}, Gradient Output Sample Values: [{gradOutputSample}], Gradient Sample Values: [{grad}]",
                    predicted.GetSampleData(), target.GetSampleData(), grad.GetSampleData());
            }
            return grad;
        }
    }
}
