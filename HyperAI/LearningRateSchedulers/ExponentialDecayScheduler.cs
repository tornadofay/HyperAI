using HyperMath.src.Core.ActivationFunctions;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperAI.LearningRateSchedulers
{
    //  private readonly ILogger _logger;

    //public ExponentialDecayScheduler(ILogger<ReLUActivation<T>>? logger = null)
    //{
    //    _logger = logger ?? NullLogger<ReLUActivation<T>>.Instance;
    //}

    //GetLearningRate
    //if (_logger.IsEnabled(LogLevel.Debug))
    //{
    //    _logger.LogDebug("Get Learning Rate completed with Input Initial Learning Rate: [{initialLearningRate}], Decay Rate: [{decayRate}], Decay Steps: [{decaySteps}], Epoch: [{epoch}], Exponent: [{exponent}], Rate: [{rate}]",
    //         initialLearningRate, decayRate, decaySteps,  epoch, exponent, rate);
    //}

    public class ExponentialDecayScheduler<T> : ILearningRateScheduler<T>
              where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly T initialLearningRate;
        private readonly T decayRate;
        private readonly int decaySteps;

        private readonly ILogger _logger;

        public ExponentialDecayScheduler(T initialLearningRate, T decayRate, int decaySteps, ILogger<ExponentialDecayScheduler<T>>? logger = null)
        {
            this.initialLearningRate = initialLearningRate;
            this.decayRate = decayRate;
            this.decaySteps = decaySteps;

            _logger = logger ?? NullLogger<ExponentialDecayScheduler<T>>.Instance;
        }

        public T GetLearningRate(int epoch)
        {
            T exponent = T.CreateChecked((float)epoch / decaySteps);
            T rate = initialLearningRate * T.Pow(decayRate, exponent);

            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Get Learning Rate completed with Input Initial Learning Rate: [{initialLearningRate}], Decay Rate: [{decayRate}], Decay Steps: [{decaySteps}], Epoch: [{epoch}], Exponent: [{exponent}], Rate: [{rate}]",
                     initialLearningRate, decayRate, decaySteps, epoch, exponent, rate);
            }

            return rate;
        }
    }
}
