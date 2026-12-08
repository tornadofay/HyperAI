using HyperMath.src.Core.Initializers;
using Microsoft.Extensions.Logging;
using System.Numerics;

namespace HyperAI.LearningRateSchedulers
{
    public enum LearningRateSchedulerType
    {
        None,
        ExponentialDecay,
        //StepDecay,
        // Add other scheduler types as needed
    }
}

namespace HyperAI.LearningRateSchedulers.Factory
{
    public static class LearningRateSchedulerFactory<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public static ILearningRateScheduler<T>? CreateScheduler(LearningRateSchedulerType schedulerType, T initialLearningRate, int? stepSize = null, T? decayRate = null, 
            ILoggerFactory? loggerFactory = null)
        {
            return schedulerType switch
            {
                LearningRateSchedulerType.None => null,
                LearningRateSchedulerType.ExponentialDecay => new ExponentialDecayScheduler<T>(initialLearningRate, decayRate ?? T.One, stepSize ?? 1, loggerFactory?.CreateLogger<ExponentialDecayScheduler<T>>()),
                // Add other schedulers
                _ => throw new NotSupportedException($"Scheduler type {schedulerType} is not supported.")
            };
        }
    }
}
