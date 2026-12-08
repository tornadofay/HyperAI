using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.ActivationFunctions
{
    public class SoftplusActivation<T> : IActivationFunction<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {

        private readonly ILogger _logger;

        //Constructor
        public SoftplusActivation(ILogger<SoftplusActivation<T>>? logger = null)
        {
            _logger = logger ?? NullLogger<SoftplusActivation<T>>.Instance;
        }
        

        public Tensor<T> Forward(Tensor<T> input)
        {
            var output = input.ScalarOperation(x => T.Log(T.One + T.Exp(x)), OperationType.Other);

            //Forward: before return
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
            var derivative = input.ScalarOperation(x => T.One / (T.One + T.Exp(-x)), OperationType.Other);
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
