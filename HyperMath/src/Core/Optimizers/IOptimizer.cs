using HyperMath.src.Core.Tensor;
using System.Numerics;

namespace HyperMath.src.Core.Optimizers
{
    //private readonly ILogger _logger;

    //public AdamOptimizer(ILogger<AdamOptimizer<T>> logger = null)
    //{
    //    _logger = logger ?? NullLogger<AdamOptimizer<T>>.Instance;
    //}

    //if (_logger.IsEnabled(LogLevel.Debug))
    //{
    //    _logger.LogDebug("Update completed with Input Shape: [{parameters}], Gradients Shape: [{gradients}], " +
    //        "LearningRate: [{LearningRate}], Beta 1: [{beta1}], Beta 2: [{beta2}], Epsilon: [{epsilon}], " +
    //        "M Shape: [{m}], V Shape: [{v}], T: [{t}]",
    //         parameters.GetShapeString(), gradients.GetShapeString(), LearningRate, beta1, beta2, epsilon, m.GetShapeString(), v.GetShapeString(), t);
    //}
    //if (_logger.IsEnabled(LogLevel.Trace))
    //{
    //    _logger.LogTrace("Update Input Sample Values: [{parameters}], Gradients Sample Values: [{gradients}], M Sample Values: [{m}], V Sample Values: [{v}]",
    //        parameters.GetSampleData(), gradients.GetSampleData(), m.GetSampleData(), v.GetSampleData());
    //}

    public interface IOptimizer<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        T LearningRate { get; set; }
        void Update(Tensor<T> parameters, Tensor<T> gradients);
    }
}
