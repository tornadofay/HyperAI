using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.ActivationFunctions
{
    public class IdentityActivation<T> : IActivationFunction<T> 
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {

        private readonly ILogger _logger;

       
        public IdentityActivation(ILogger<IdentityActivation<T>>? logger = null)
        {
            _logger = logger ?? NullLogger<IdentityActivation<T>>.Instance;
        }


        public Tensor<T> Forward(Tensor<T> input)
        {
            // Identity function: output = input
            //  return (Tensor<T>)input.Clone();

            //Forward: before return
            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Forward pass completed with Input Shape: [{InputShape}], Output Shape: [{OutputShape}]",
                     input.GetShapeString(), input.GetShapeString());
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Forward pass Input Sample Values: [{inputSample}], Output Sample Values: [{outputSample}]",
                    input.GetSampleData(), input.GetSampleData());
            }
            return input;
        }

        public Tensor<T> Backward(Tensor<T> output, Tensor<T> gradOutput)
        {
            // Derivative of identity function is 1
            //return (Tensor<T>)gradOutput.Clone();

            //Backward: before return
            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Backward pass completed with Input Shape [{InputShape}], GradOutput Shape [{GradOutputShape}], GradInput Shape [{GradInputShape}]",
                     output.GetShapeString(), gradOutput.GetShapeString(), gradOutput.GetShapeString());
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Backward pass Input Sample Values: {inputSample}, Gradient Output Sample Values: [{gradOutputSample}], Gradient Input Sample Values: [{gradInputSample}]",
                    output.GetSampleData(), gradOutput.GetSampleData(), gradOutput.GetSampleData());
            }
            return gradOutput;
        }
    }
}
