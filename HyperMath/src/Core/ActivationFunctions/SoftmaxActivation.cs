using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.ActivationFunctions
{
    public class SoftmaxActivation<T> : IActivationFunction<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly int axis;
        private readonly ILogger _logger;
        private Tensor<T>? _lastOutput;

        public SoftmaxActivation(int axis = -1, ILogger<SoftmaxActivation<T>>? logger = null)
        {
            this.axis = axis;
            _logger = logger ?? NullLogger<SoftmaxActivation<T>>.Instance;
        }

        public Tensor<T> Forward(Tensor<T> input)
        {
            var output = input.Softmax(axis);
            _lastOutput = output;

            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Forward pass completed with Input Shape: [{InputShape}], Output Shape: [{OutputShape}]",
                     input.GetShapeString(), output.GetShapeString());
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Forward pass Input Sample Values: [{inputSample}], Output Sample Values: [{outputSample}]",
                    input.GetSampleData(), output.GetSampleData());
            }

            return output;
        }

        public Tensor<T> Backward(Tensor<T> input, Tensor<T> gradOutput)
        {
            // Use cached softmax output from Forward. Fallback computes softmax only when cache is unavailable.
            var softmaxOutput = _lastOutput ?? input.Softmax(axis);

            var gradTimesSoftmax = softmaxOutput.Multiply(gradOutput);
            var sumGradTimesSoftmax = gradTimesSoftmax.Sum(axis, keepDims: true);
            var gradInput = softmaxOutput.Multiply(gradOutput.Subtract(sumGradTimesSoftmax));

            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Backward pass completed with Input Shape [{InputShape}], GradOutput Shape [{GradOutputShape}], GradInput Shape [{GradInputShape}]",
                     input.GetShapeString(), gradOutput.GetShapeString(), gradInput.GetShapeString());
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Backward pass Input Sample Values: {inputSample}, Gradient Output Sample Values: [{gradOutputSample}], Gradient Input Sample Values: [{gradInputSample}]",
                    input.GetSampleData(), gradOutput.GetSampleData(), gradInput.GetSampleData());
            }

            return gradInput;
        }
    }
}
