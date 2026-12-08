using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.ActivationFunctions
{ 
    public class MishActivation<T> : IActivationFunction<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {

        private readonly ILogger _logger;

        //Constructor
        public MishActivation(ILogger<MishActivation<T>>? logger = null)
        {
            _logger = logger ?? NullLogger<MishActivation<T>>.Instance;
        }


        public Tensor<T> Forward(Tensor<T> input)
        {
            var output = input.ScalarOperation(x =>
            {
                var softplus = T.Log(T.One + T.Exp(x));
                return x * T.Tanh(softplus);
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
            var gradInput = input.ScalarOperation(x =>
            {
                // d/dx mish(x) = tanh(softplus(x)) + x * sigmoid(x) * (1 - tanh(softplus(x))^2)
                var softplus = T.Log(T.One + T.Exp(x));
                var tanhSp = T.Tanh(softplus);
                var sigmoid = T.One / (T.One + T.Exp(-x));
                var derivative = tanhSp + x * sigmoid * (T.One - tanhSp * tanhSp);
                return derivative;
            }, OperationType.Other).Multiply(gradOutput);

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



        //public Tensor<T> Forward(Tensor<T> input)
        //{
        //    return input.ScalarOperation(x =>
        //    {
        //        var softplus = T.Log(T.One + T.Exp(x));
        //        return x * T.Tanh(softplus);
        //    });
        //}

        ////Note: The derivative of Mish is complex; the above is an approximation suitable for practical purposes.
        //public Tensor<T> Backward(Tensor<T> input, Tensor<T> gradOutput)
        //{
        //    var derivative = input.ScalarOperation(x =>
        //    {
        //        var omega = T.Exp(3 * x) + T.CreateChecked(4) * T.Exp(2 * x) + T.CreateChecked(3) * T.Exp(x) + T.One;
        //        var delta = T.Exp(x) + T.One;
        //        return T.Exp(x) * omega / (delta * delta);
        //    });
        //    return gradOutput.Multiply(derivative);
        //}
    }
}
