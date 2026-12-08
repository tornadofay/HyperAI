using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.ActivationFunctions
{
    public class SigmoidActivation<T> : IActivationFunction<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private Tensor<T>? lastOutput;

        private readonly ILogger _logger;

        public SigmoidActivation(ILogger<SigmoidActivation<T>>? logger = null)
        {
            _logger = logger ?? NullLogger<SigmoidActivation<T>>.Instance;
        }

      
        public Tensor<T> Forward(Tensor<T> input)
        {
            lastOutput = input.ScalarOperation(x => T.One / (T.One + T.Exp(-x)), OperationType.Other);

            //Forward: before return
            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Forward pass completed with Input Shape: [{InputShape}], Output Shape: [{OutputShape}]",
                     input.GetShapeString(), lastOutput.GetShapeString());
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Forward pass Input Sample Values: [{inputSample}], Output Sample Values: [{outputSample}]",
                    input.GetSampleData(), lastOutput.GetSampleData());
            }
            return lastOutput;
        }

        public Tensor<T> Backward(Tensor<T> input, Tensor<T> gradOutput)
        {
            if (lastOutput == null)
                throw new InvalidOperationException("Forward must be called before Backward.");

            var derivative = lastOutput.Multiply(lastOutput.OneSubtract());
            var gradInput = gradOutput.Multiply(derivative);

            //Backward: before return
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
