//using Microsoft.VisualBasic;
//using System;
//using System.Collections.Generic;
//using System.Linq;
//using System.Numerics;
//using ILNumerics;

//namespace HyperAI.Core.Transformers
//{
//    public abstract class Layer
//    {
//        protected ILArray<double> Weights;
//        protected ILArray<double> Biases;
//        protected ILArray<double> Inputs;
//        protected ILArray<double> Outputs;
//        public abstract ILArray<double> Forward(ILArray<double> input);
//        public abstract ILArray<double> Backward(ILArray<double> outputGradient, double learningRate);
//    }

//    public class DenseLayer : Layer
//    {
//        private readonly int inputSize;
//        private readonly int outputSize;
//        private readonly IActivationFunction activationFunction;

//        public DenseLayer(int inputSize, int outputSize, IActivationFunction activationFunction)
//        {
//            this.inputSize = inputSize;
//            this.outputSize = outputSize;
//            this.activationFunction = activationFunction;

//            Weights = ILMath.rand(outputSize, inputSize);
//            Biases = ILMath.zeros(outputSize, 1);
//        }

//        public override ILArray<double> Forward(ILArray<double> input)
//        {
//            Inputs = input;
//            ILArray<double> weightedSum = ILMath.multiply(Weights, input) + Biases;
//            Outputs = activationFunction.Activate(weightedSum);
//            return Outputs;
//        }

//        public override ILArray<double> Backward(ILArray<double> outputGradient, double learningRate)
//        {
//            ILArray<double> activationGradient = activationFunction.Derivative(Outputs);
//            ILArray<double> delta = outputGradient * activationGradient;
//            ILArray<double> weightsGradient = ILMath.multiply(delta, ILMath.transpose(Inputs));
//            ILArray<double> inputGradient = ILMath.multiply(ILMath.transpose(Weights), delta);

//            Weights -= learningRate * weightsGradient;
//            Biases -= learningRate * delta;

//            return inputGradient;
//        }
//    }

//    public interface IActivationFunction
//    {
//        ILArray<double> Activate(ILArray<double> x);
//        ILArray<double> Derivative(ILArray<double> x);
//    }

//    public class ReLU : IActivationFunction
//    {
//        public ILArray<double> Activate(ILArray<double> x)
//        {
//            return ILMath.max(x, 0);
//        }

//        public ILArray<double> Derivative(ILArray<double> x)
//        {
//            return x > 0;
//        }
//    }

//    public class Sigmoid : IActivationFunction
//    {
//        public ILArray<double> Activate(ILArray<double> x)
//        {
//            return 1 / (1 + ILMath.exp(-x));
//        }

//        public ILArray<double> Derivative(ILArray<double> x)
//        {
//            ILArray<double> sigmoid = Activate(x);
//            return sigmoid * (1 - sigmoid);
//        }
//    }

//    public class BatchNormalization : Layer
//    {
//        private readonly double epsilon = 1e-5;
//        private readonly double momentum = 0.99;
//        private ILArray<double> runningMean;
//        private ILArray<double> runningVariance;
//        private ILArray<double> gamma;
//        private ILArray<double> beta;

//        public BatchNormalization(int featureSize)
//        {
//            runningMean = ILMath.zeros(featureSize, 1);
//            runningVariance = ILMath.ones(featureSize, 1);
//            gamma = ILMath.ones(featureSize, 1);
//            beta = ILMath.zeros(featureSize, 1);
//        }

//        public override ILArray<double> Forward(ILArray<double> input)
//        {
//            Inputs = input;
//            ILArray<double> mean = ILMath.mean(input, 1);
//            ILArray<double> variance = ILMath.var(input, 1);

//            runningMean = momentum * runningMean + (1 - momentum) * mean;
//            runningVariance = momentum * runningVariance + (1 - momentum) * variance;

//            ILArray<double> normalized = (input - mean) / ILMath.sqrt(variance + epsilon);
//            Outputs = gamma * normalized + beta;
//            return Outputs;
//        }

//        public override ILArray<double> Backward(ILArray<double> outputGradient, double learningRate)
//        {
//            int batchSize = Inputs.S[1];
//            ILArray<double> mean = ILMath.mean(Inputs, 1);
//            ILArray<double> variance = ILMath.var(Inputs, 1);

//            ILArray<double> normalized = (Inputs - mean) / ILMath.sqrt(variance + epsilon);
//            ILArray<double> gammaGradient = ILMath.sum(outputGradient * normalized, 1);
//            ILArray<double> betaGradient = ILMath.sum(outputGradient, 1);
//            ILArray<double> normalizedGradient = outputGradient * gamma;
//            ILArray<double> varianceGradient = ILMath.sum(normalizedGradient * (Inputs - mean) * -0.5 * ILMath.pow(variance + epsilon, -1.5), 1);
//            ILArray<double> meanGradient = ILMath.sum(normalizedGradient * -1 / ILMath.sqrt(variance + epsilon), 1) +
//            varianceGradient * ILMath.sum(-2 * (Inputs - mean), 1) / batchSize;
//            ILArray<double> inputGradient = normalizedGradient / ILMath.sqrt(variance + epsilon) +
//                                            varianceGradient * 2 * (Inputs - mean) / batchSize +
//                                            meanGradient / batchSize;

//            gamma -= learningRate * gammaGradient;
//            beta -= learningRate * betaGradient;

//            return inputGradient;
//        }
//    }

//    public class NeuralNetwork
//    {
//        private readonly List<Layer> layers = new List<Layer>();
//        public void AddLayer(Layer layer)
//        {
//            layers.Add(layer);
//        }

//        public ILArray<double> FeedForward(ILArray<double> input)
//        {
//            ILArray<double> output = input;
//            foreach (var layer in layers)
//            {
//                output = layer.Forward(output);
//            }
//            return output;
//        }

//        public void Backpropagate(ILArray<double> input, ILArray<double> target, double learningRate)
//        {
//            ILArray<double> output = FeedForward(input);
//            ILArray<double> error = output - target;

//            for (int i = layers.Count - 1; i >= 0; i--)
//            {
//                error = layers[i].Backward(error, learningRate);
//            }
//        }

//        public void Train(ILArray<double> inputs, ILArray<double> targets, int epochs, double learningRate, int batchSize)
//        {
//            int numSamples = inputs.S[1];
//            for (int epoch = 0; epoch < epochs; epoch++)
//            {
//                for (int i = 0; i < numSamples; i += batchSize)
//                {
//                    int endIndex = Math.Min(i + batchSize, numSamples);
//                    ILArray<double> batchInputs = inputs.Subarray<double>(ILMath.r(0, inputs.S[0] - 1), ILMath.r(i, endIndex - 1));
//                    ILArray<double> batchTargets = targets.Subarray<double>(ILMath.r(0, targets.S[0] - 1), ILMath.r(i, endIndex - 1));

//                    Backpropagate(batchInputs, batchTargets, learningRate);
//                }
//            }
//        }
//    }
//}
