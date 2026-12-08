using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;
using System.Numerics.Tensors;

namespace HyperAI.Core.Interfaces
{
    //private readonly ILogger _logger;

    //Constructor
    //public ReLUActivation(ILogger<ReLUActivation<T>>? logger = null)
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

    public interface IActivationFunction<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        /// <summary>
        /// Performs the forward pass of the activation function.
        /// </summary>
        /// <param name="input">Input tensor.</param>
        /// <returns>Output tensor after activation.</returns>
        Tensor<T> Forward(Tensor<T> input);

        /// <summary>
        /// Performs the backward pass, computing the gradient of the loss with respect to the input.
        /// </summary>
        /// <param name="input">Input tensor during the forward pass.</param>
        /// <param name="gradOutput">Gradient of the loss with respect to the output.</param>
        /// <returns>Gradient of the loss with respect to the input.</returns>
        Tensor<T> Backward(Tensor<T> input, Tensor<T> gradOutput);
    }
}
