using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.ActivationFunctions
{
    public class HardTanhActivation<T> : IActivationFunction<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {

        private readonly ILogger _logger;


        public HardTanhActivation(ILogger<HardTanhActivation<T>>? logger = null)
        {
            _logger = logger ?? NullLogger<HardTanhActivation<T>>.Instance;
        }


        public Tensor<T> Forward(Tensor<T> input)
        {
            var output= input.ScalarOperation(x =>
            {
                if (x < T.CreateChecked(-1)) return T.CreateChecked(-1);
                if (x > T.CreateChecked(1)) return T.CreateChecked(1);
                return x;
            }, OperationType.Other);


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
            var derivative = input.ScalarOperation(x => x > T.CreateChecked(-1) && x < T.CreateChecked(1) ? T.One : T.Zero, OperationType.Other);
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
