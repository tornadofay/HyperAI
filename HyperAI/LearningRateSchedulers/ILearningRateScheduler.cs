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

    public interface ILearningRateScheduler<T> 
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        T GetLearningRate(int epoch);
    }
}
