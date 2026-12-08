using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;


//private readonly ILogger _logger;

//Constructor
//public ReLUActivation(ILogger<ReLUActivation<T>> logger = null)
//{
//    _logger = logger ?? NullLogger<ReLUActivation<T>>.Instance;
//}

//Forward: before return
//if (_logger.IsEnabled(LogLevel.Debug))
//{
//    _logger.LogDebug("Forward pass completed with Input Shape: [{InputShape}], Output Shape: [{OutputShape}]",
//         input.GetShapeString(), output.GetShapeString());
//}
//if (_logger.IsEnabled(LogLevel.Trace))
//{
//    _logger.LogTrace("Forward pass Input Sample Values: [{inputSample}], Output Sample Values: [{outputSample}]",
//        input.GetSampleData(), output.GetSampleData());
//}

//Backward: before return
//if (_logger.IsEnabled(LogLevel.Debug))
//{
//    _logger.LogDebug("Backward pass completed with Input Shape [{InputShape}], GradOutput Shape [{GradOutputShape}], GradInput Shape [{GradInputShape}]",
//         input.GetShapeString(), gradOutput.GetShapeString(), gradInput.GetShapeString());
//}
//if (_logger.IsEnabled(LogLevel.Trace))
//{
//    _logger.LogTrace("Backward pass Input Sample Values: {inputSample}, Gradient Output Sample Values: [{gradOutputSample}], Gradient Input Sample Values: [{gradInputSample}]",
//        input.GetSampleData(), gradOutput.GetSampleData(), gradInput.GetSampleData());
//}

namespace HyperMath.src.Core.ActivationFunctions
{
    public class ReLUActivation<T> : IActivationFunction<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly ILogger _logger;

        public ReLUActivation(ILogger<ReLUActivation<T>>? logger = null)
        {
            _logger = logger ?? NullLogger<ReLUActivation<T>>.Instance;
        }

        public Tensor<T> Forward(Tensor<T> input)
        {
            var output = input.ScalarOperation(x => T.Max(x, T.Zero), OperationType.Other);

            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Forward pass completed with Input Shape: [{InputShape}], Output Shape: [{OutputShape}]",
                     input.GetShapeString(), output.GetShapeString());
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Input Sample Values: [{inputSample}], Output Sample Values: [{outputSample}]",
                    input.GetSampleData(), output.GetSampleData());
            }

            return output;
        }

        //public Tensor<T> Backward(Tensor<T> input, Tensor<T> gradOutput)
        //{
        //    return input.ElementWiseOperation(gradOutput, (x, grad) => x > T.Zero ? grad : T.Zero);
        //}

        public Tensor<T> Backward(Tensor<T> input, Tensor<T> gradOutput)
        {
            var gradInput = input.ElementWiseOperation(gradOutput, (x, grad) =>
            {
                return x > T.Zero ? grad : T.Zero;// x.CompareTo(T.Zero) > 0 ? grad : T.Zero;
            }, OperationType.Other);

            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Backward pass completed with Input Shape [{InputShape}], GradOutput Shape [{GradOutputShape}], GradInput Shape [{GradInputShape}]",
                     input.GetShapeString(), gradOutput.GetShapeString(), gradInput.GetShapeString());
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Input Sample Values: {inputSample}, Gradient Output Sample Values: [{gradOutputSample}], Gradient Input Sample Values: [{gradInputSample}]",
                    input.GetSampleData(), gradOutput.GetSampleData(), gradInput.GetSampleData());
            }

            return gradInput;
        }
    }
}
