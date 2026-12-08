using HyperMath.src.Core.Tensor;
using HyperMath.src.Utils;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;

namespace HyperMath.src.Core.ActivationFunctions
{
    public class GELUActivation<T> : IActivationFunction<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {

        private readonly ILogger _logger;
       
        public GELUActivation(ILogger<GELUActivation<T>>? logger = null)
        {
            _logger = logger ?? NullLogger<GELUActivation<T>>.Instance;
        }

        public Tensor<T> Forward(Tensor<T> input)
        {
            var output = input.ScalarOperation(x =>
            {
                // GELU activation using erf
                T sqrt2 = T.Sqrt(T.CreateChecked(2));
                T half = T.CreateChecked(0.5);
                T erfInput = x / sqrt2;
                T erfValue = Ut<T>.Erf(erfInput); // Use the Ut<T>.Erf method
                return x * half * (T.One + erfValue);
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
            var gradInput=  input.ScalarOperation(x =>
            {
                T sqrt2 = T.Sqrt(T.CreateChecked(2));
                T sqrt2Pi = T.Sqrt(T.CreateChecked(2 * Math.PI));
                T half = T.CreateChecked(0.5);

                // Compute phi(x) = exp(-0.5 * x^2) / sqrt(2 * pi)
                T xSquared = x * x;
                T negHalfXSquared = -half * xSquared;
                T expTerm = T.Exp(negHalfXSquared);
                T phiX = expTerm / sqrt2Pi;

                // Compute Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))
                T erfInput = x / sqrt2;
                T erfValue = Ut<T>.Erf(erfInput);
                T phiXcum = half * (T.One + erfValue);

                // Derivative: dGELU/dx = Phi(x) + x * phi(x)
                T derivative = phiXcum + x * phiX;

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
    }
}
