using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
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

    public class AdamOptimizer<T> : IOptimizer<T>
            where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public T LearningRate { get; set; }
        private readonly T beta1;
        private readonly T beta2;
        private readonly T epsilon;
        private readonly Dictionary<Tensor<T>, (Tensor<T> m, Tensor<T> v, int t)> optimizerStates;

        private readonly ILogger _logger;


        public AdamOptimizer(T learningRate, T beta1, T beta2, ILogger<AdamOptimizer<T>>? logger = null)
        {
            LearningRate = learningRate;
            this.beta1 = beta1;
            this.beta2 = beta2;
            this.epsilon = T.CreateChecked(1e-12);
            // Key by parameter tensor identity, not tensor value/content.
            optimizerStates = new Dictionary<Tensor<T>, (Tensor<T> m, Tensor<T> v, int t)>(ReferenceEqualityComparer.Instance);
            _logger = logger ?? NullLogger<AdamOptimizer<T>>.Instance;
        }

        public void Update(Tensor<T> parameters, Tensor<T> gradients)
        {
            if (!optimizerStates.ContainsKey(parameters))
            {
                // Optimizer state is persistent across batches, so it must not be
                // allocated from an ambient batch arena.
                var previousArena = Tensor<T>.AmbientArena;
                Tensor<T>.SetAmbientArena(null);
                try
                {
                    optimizerStates[parameters] = (Tensor<T>.ZerosLike(parameters), Tensor<T>.ZerosLike(parameters), 0);
                }
                finally
                {
                    Tensor<T>.SetAmbientArena(previousArena);
                }
            }

            var (m, v, t) = optimizerStates[parameters];
            t += 1;

            Tensor<T>.FusedAdamUpdate(parameters, gradients, m, v, beta1, beta2, epsilon, LearningRate, t);

            optimizerStates[parameters] = (m, v, t);

            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Update completed with Input Shape: [{parameters}], Gradients Shape: [{gradients}], " +
                    "LearningRate: [{LearningRate}], Beta 1: [{beta1}], Beta 2: [{beta2}], Epsilon: [{epsilon}], " +
                    "M Shape: [{m}], V Shape: [{v}], T: [{t}]",
                     parameters.GetShapeString(), gradients.GetShapeString(), LearningRate, beta1, beta2, epsilon, m.GetShapeString(), v.GetShapeString(), t);
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Update Input Sample Values: [{parameters}], Gradients Sample Values: [{gradients}], M Sample Values: [{m}], V Sample Values: [{v}]",
                    parameters.GetSampleData(), gradients.GetSampleData(), m.GetSampleData(), v.GetSampleData());
            }
        }

        //public T LearningRate { get; set; }
        //private readonly T beta1;
        //private readonly T beta2;
        //private readonly T epsilon;
        //private Dictionary<Tensor<T>, (Tensor<T> m, Tensor<T> v, int t)> optimizerStates;

        //public AdamOptimizer(T learningRate, T beta1 = default, T beta2 = default, T epsilon = default)
        //{
        //    this.LearningRate = learningRate;
        //    this.beta1 = beta1;
        //    this.beta2 = beta2;
        //    this.epsilon = epsilon;
        //    optimizerStates = new Dictionary<Tensor<T>, (Tensor<T>, Tensor<T>, int)>();
        //}

        //public void Update(Tensor<T> parameters, Tensor<T> gradients)
        //{
        //    if (!optimizerStates.ContainsKey(parameters))
        //    {
        //        optimizerStates[parameters] = (Tensor<T>.ZerosLike(parameters), Tensor<T>.ZerosLike(parameters), 0);
        //    }

        //    var (m, v, t) = optimizerStates[parameters];
        //    t += 1;

        //    // m = beta1 * m + (1 - beta1) * gradients
        //    m.MultiplyScalarInPlace(beta1);
        //    m.AddInPlace(gradients.MultiplyScalar(T.One - beta1));

        //    // v = beta2 * v + (1 - beta2) * gradients^2
        //    v.MultiplyScalarInPlace(beta2);
        //    var gradSquared = gradients.Multiply(gradients);
        //    v.AddInPlace(gradSquared.MultiplyScalar(T.One - beta2));

        //    // Bias correction
        //    T tAsT = T.CreateChecked(t);
        //    T oneMinusBeta1PowT = T.One - T.Pow(beta1, tAsT);
        //    T oneMinusBeta2PowT = T.One - T.Pow(beta2, tAsT);

        //    T biasCorrectedLearningRate = LearningRate * T.Sqrt(oneMinusBeta2PowT) / oneMinusBeta1PowT;

        //    // Update parameters
        //    var mHat = m.DivideScalar(oneMinusBeta1PowT);
        //    var vHat = v.DivideScalar(oneMinusBeta2PowT);

        //    var denom = vHat.ScalarOperation(x => T.Sqrt(x) + epsilon);
        //    var update = mHat.ElementWiseOperation(denom, (mh, vh) => mh / vh);

        //    parameters.SubtractInPlace(update.MultiplyScalar(biasCorrectedLearningRate));

        //    // Update optimizer state
        //    optimizerStates[parameters] = (m, v, t);
        //}
    }
}
