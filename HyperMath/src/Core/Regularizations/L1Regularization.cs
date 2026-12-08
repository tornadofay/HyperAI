using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.Regularizations
{

    //private readonly ILogger _logger;

    //public L1Regularization(ILogger<L1Regularization<T>>? logger = null)
    //{
    //    _logger = logger ?? NullLogger<L1Regularization<T>>.Instance;
    //}

    //ComputePenalty
    //    if (_logger.IsEnabled(LogLevel.Debug))
    //            {
    //                _logger.LogDebug("Compute Penalty completed with Parameters Shape: [{parameters}], Penalty: [{penalty}]",
    //                     parameters.GetShapeString(), penalty);
    //            }
    //if (_logger.IsEnabled(LogLevel.Trace))
    //{
    //    _logger.LogTrace("Compute Penalty Parameters Sample Values: [{parameters}]", parameters.GetSampleData());
    //}

    //ComputeGradient
    //    if (_logger.IsEnabled(LogLevel.Debug))
    //            {
    //                _logger.LogDebug("Compute Gradient completed with Parameters Shape [{InputShape}], Gradient Shape [{grad}]",
    //                     parameters.GetShapeString(), grad.GetShapeString());
    //            }
    //if (_logger.IsEnabled(LogLevel.Trace))
    //{
    //    _logger.LogTrace("Compute Gradient Parameters Sample Values: {inputSample}, Gradient Sample Values: [{grad}]",
    //        parameters.GetSampleData(), grad.GetSampleData());
    //}

    public class L1Regularization<T> : IRegularization<T>
                where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly T lambda;

        private readonly ILogger _logger;

        public L1Regularization(T lambda, ILogger<L1Regularization<T>>? logger = null)
        {
            this.lambda = lambda;
            _logger = logger ?? NullLogger<L1Regularization<T>>.Instance;
        }

        public T ComputePenalty(Tensor<T> parameters)
        {
            var absParams = parameters.ScalarOperation(x => T.Abs(x), OperationType.Other);
            var penalty = absParams.Sum() * lambda;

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
            var grad = parameters.ScalarOperation(x => x > T.Zero ? lambda : x < T.Zero ? -lambda : T.Zero, OperationType.Other);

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
