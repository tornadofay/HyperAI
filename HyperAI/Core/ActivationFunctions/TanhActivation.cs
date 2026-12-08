using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Logging;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;
using HyperAI.Core.Interfaces;
using System.Numerics.Tensors;

namespace HyperAI.Core.ActivationFunctions
{

    public class TanhActivation<T> : IActivationFunction<T>
         where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private Tensor<T> _lastOutput; // Store output from the forward pass
        private readonly ILogger _logger;

        public TanhActivation(ILogger<TanhActivation<T>>? logger = null)
        {
            _logger = logger ?? NullLogger<TanhActivation<T>>.Instance;
        }

        public Tensor<T> Forward(in ReadOnlyTensorSpan<T> input)
        {
            // Use Tensor.Tanh directly instead of ScalarOperation which creates a new tensor
            _lastOutput = Tensor.Tanh(input); // Efficient Tanh computation

            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Forward pass completed with Input Shape: [{InputShape}], Output Shape: [{OutputShape}]",
                     input.GetShapeString(), _lastOutput.GetShapeString());
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Forward pass Input Sample Values: [{inputSample}], Output Sample Values: [{outputSample}]",
                    input.GetSampleData(), _lastOutput.GetSampleData());
            }
            return _lastOutput;
        }


        public Tensor<T> Backward(Tensor<T> input, Tensor<T> gradOutput)
        {
            if (_lastOutput == null)
                throw new InvalidOperationException("Forward must be called before Backward.");

            // Derivative of tanh(x) is 1 - tanh^2(x)
            //Elementwise operation using operator
            var gradInput = (T.One - (_lastOutput * _lastOutput)) * gradOutput;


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

    //public class TanhActivation<T> : IActivationFunction<T>
    //    where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    //{
    //    private Tensor<T> lastOutput;


    //    private readonly ILogger _logger;

    //    //Constructor
    //    public TanhActivation(ILogger<TanhActivation<T>>? logger = null)
    //    {
    //        _logger = logger ?? NullLogger<TanhActivation<T>>.Instance;
    //    }





    //    public Tensor<T> Forward(in ReadOnlyTensorSpan<T> input)
    //    {
    //        lastOutput = input.ScalarOperation(x => T.Tanh(x), OperationType.Other);
    //        lastOutput = Tensor.Tanh<T>(input);
    //        //Forward: before return
    //        if (_logger.IsEnabled(LogLevel.Debug))
    //        {
    //            _logger.LogDebug("Forward pass completed with Input Shape: [{InputShape}], Output Shape: [{OutputShape}]",
    //                 input.GetShapeString(), lastOutput.GetShapeString());
    //        }
    //        if (_logger.IsEnabled(LogLevel.Trace))
    //        {
    //            _logger.LogTrace("Forward pass Input Sample Values: [{inputSample}], Output Sample Values: [{outputSample}]",
    //                input.GetSampleData(), lastOutput.GetSampleData());
    //        }
    //        return lastOutput;
    //    }

    //    public Tensor<T> Backward(Tensor<T> input, Tensor<T> gradOutput)
    //    {
    //        if (lastOutput == null)
    //            throw new InvalidOperationException("Forward must be called before Backward.");

    //        // Derivative of tanh(x) is 1 - tanh^2(x)
    //        var gradInput = lastOutput.ElementWiseOperation(gradOutput, (output, grad) => (T.One - output * output) * grad, OperationType.Other);

    //        //Backward: before return
    //        if (_logger.IsEnabled(LogLevel.Debug))
    //        {
    //            _logger.LogDebug("Backward pass completed with Input Shape [{InputShape}], GradOutput Shape [{GradOutputShape}], GradInput Shape [{GradInputShape}]",
    //                 input.GetShapeString(), gradOutput.GetShapeString(), gradInput.GetShapeString());
    //        }
    //        if (_logger.IsEnabled(LogLevel.Trace))
    //        {
    //            _logger.LogTrace("Backward pass Input Sample Values: {inputSample}, Gradient Output Sample Values: [{gradOutputSample}], Gradient Input Sample Values: [{gradInputSample}]",
    //                input.GetSampleData(), gradOutput.GetSampleData(), gradInput.GetSampleData());
    //        }

    //        return gradInput;
    //    }
    //}
}
