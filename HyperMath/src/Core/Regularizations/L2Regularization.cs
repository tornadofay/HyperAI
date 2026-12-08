using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.Regularizations
{
    public class L2Regularization<T> : IRegularization<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly T lambda;

        private readonly ILogger _logger;


        public L2Regularization(T lambda, ILogger<L2Regularization<T>>? logger = null)
        {
            this.lambda = lambda;
            _logger = logger ?? NullLogger<L2Regularization<T>>.Instance;
        }

        public T ComputePenalty(Tensor<T> parameters)
        {
            var squared = parameters.Multiply(parameters);
            var penalty = squared.Sum() * (lambda / T.CreateChecked(2));

            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Compute Penalty completed with Parameters Shape: [{parameters}], Penalty: [{penalty}]",
                     parameters.GetShapeString(), penalty);
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Compute Penalty Parameters Sample Values: [{parameters}]", parameters.GetSampleData());
            }

            return penalty;
        }

        public Tensor<T> ComputeGradient(Tensor<T> parameters)
        {
            var grad = parameters.MultiplyScalar(lambda);

            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Compute Gradient completed with Parameters Shape [{InputShape}], Gradient Shape [{grad}]",
                     parameters.GetShapeString(), grad.GetShapeString());
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Compute Gradient Parameters Sample Values: {inputSample}, Gradient Sample Values: [{grad}]",
                    parameters.GetSampleData(), grad.GetSampleData());
            }

            return grad;
        }
    }
}
