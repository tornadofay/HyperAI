using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.Optimizers
{
    public class SGDOptimizer<T> : IOptimizer<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {

        private readonly ILogger _logger;

        public T LearningRate { get; set; }

        public SGDOptimizer(T learningRate, ILogger<SGDOptimizer<T>>? logger = null)
        {
            this.LearningRate = learningRate;
            _logger = logger ?? NullLogger<SGDOptimizer<T>>.Instance;
        }

        public void Update(Tensor<T> parameters, Tensor<T> gradients)
        {
            if (_logger.IsEnabled(LogLevel.Debug) || _logger.IsEnabled(LogLevel.Trace))
            {
                var scaledGradients = gradients.MultiplyScalar(LearningRate);
                parameters.SubtractInPlace(scaledGradients);

                if (_logger.IsEnabled(LogLevel.Debug))
                {
                    _logger.LogDebug("Update completed with Input Shape: [{parameters}], Gradients Shape: [{gradients}], Scaled Gradients Shape: [{scaledGradients}]," +
                        "LearningRate: [{LearningRate}]",
                         parameters.GetShapeString(), gradients.GetShapeString(), scaledGradients.GetShapeString(), LearningRate);
                }
                if (_logger.IsEnabled(LogLevel.Trace))
                {
                    _logger.LogTrace("Update Input Sample Values: [{parameters}], Gradients Sample Values: [{gradients}], Scaled Gradients Sample Values: [{scaledGradients}]",
                        parameters.GetSampleData(), gradients.GetSampleData(), scaledGradients.GetSampleData());
                }
                return;
            }

            parameters.SubtractScaledInPlace(gradients, LearningRate);
        }
    }
}
