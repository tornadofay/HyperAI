using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Logging;
using System.Numerics;

namespace HyperMath.src.Core.ActivationFunctions
{
    public class MaxoutActivation<T> : IActivationFunction<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly int pieces;
        private readonly ILogger _logger;

        public MaxoutActivation(int pieces, ILogger<MaxoutActivation<T>>? logger = null)
        {
            this.pieces = pieces;
            _logger = logger ?? NullLogger<MaxoutActivation<T>>.Instance;
        }

        public Tensor<T> Forward(Tensor<T> input)
        {
            // Input shape: [batch_size, input_features * pieces]
            int[] shape = input.Shape;
            if (shape.Length < 2)
                throw new ArgumentException("Input tensor must have at least 2 dimensions for Maxout.", nameof(input));

            if (shape[0] <= 0 || shape[1] <= 0)
                throw new ArgumentException("Input tensor dimensions must be greater than zero for Maxout.", nameof(input));

            int batchSize = shape[0];
            if (shape[1] % pieces != 0)
                throw new ArgumentException("The feature dimension size must be divisible by the number of pieces.", nameof(input));

            int inputFeatures = shape[1] / pieces;
            var reshaped = input.Reshape(batchSize, inputFeatures, pieces);
            var (maxValues, _) = reshaped.MaxWithIndices(axis: 2);
            maxValues = maxValues.Reshape(batchSize, inputFeatures);

            if (_logger.IsEnabled(LogLevel.Debug))
            {
                _logger.LogDebug("Forward pass completed with Input Shape: [{InputShape}], Output Shape: [{OutputShape}]",
                     input.GetShapeString(), maxValues.GetShapeString());
            }
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace("Forward pass Input Sample Values: [{inputSample}], Output Sample Values: [{outputSample}]",
                    input.GetSampleData(), maxValues.GetSampleData());
            }

            return maxValues;
        }

        public Tensor<T> Backward(Tensor<T> input, Tensor<T> gradOutput)
        {
            // Stateless/backward-safe: recompute max indices from input.
            int[] inputShape = input.Shape;
            if (inputShape.Length < 2)
                throw new ArgumentException("Input tensor must have at least 2 dimensions for Maxout.", nameof(input));

            int batchSize = inputShape[0];
            int inputFeaturesPieces = inputShape[1];
            if (inputFeaturesPieces % pieces != 0)
                throw new ArgumentException("The feature dimension size must be divisible by the number of pieces.", nameof(input));
            int inputFeatures = inputFeaturesPieces / pieces;

            if (gradOutput.Rank != 2 || gradOutput.ShapeUnsafeRef[0] != batchSize || gradOutput.ShapeUnsafeRef[1] != inputFeatures)
                throw new ArgumentException("gradOutput tensor must have shape [batch_size, input_features].", nameof(gradOutput));

            var reshapedInput = input.Reshape(batchSize, inputFeatures, pieces);
            var (_, indices) = reshapedInput.MaxWithIndices(axis: 2);
            indices = indices.Reshape(batchSize, inputFeatures);

            var reshapedGradInput = Tensor<T>.ZerosLike(reshapedInput);

            if (batchSize * inputFeatures >= Tensor<T>.ParallelizationThreshold)
            {
                Parallel.For(0, batchSize, i =>
                {
                    for (int j = 0; j < inputFeatures; j++)
                    {
                        int idx = int.CreateChecked(indices[i, j]);
                        reshapedGradInput[i, j, idx] = gradOutput[i, j];
                    }
                });
            }
            else
            {
                for (int i = 0; i < batchSize; i++)
                {
                    for (int j = 0; j < inputFeatures; j++)
                    {
                        int idx = int.CreateChecked(indices[i, j]);
                        reshapedGradInput[i, j, idx] = gradOutput[i, j];
                    }
                }
            }

            var gradInput = reshapedGradInput.Reshape(inputShape);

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
