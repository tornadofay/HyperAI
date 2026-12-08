using HyperAI.Core.NeuralNetworks.Factory;
using HyperAI.Core.NeuralNetworks;
using HyperAI.Loggings;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.Tensor;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using HyperAI.Visualizations;

namespace HyperTesting.HyperAITest.NeuralNetworks
{
    [TestClass]
    public class NeuralNetworkTest
    {
        //[TestMethod]
        //public void Test_NeuralNetworkForwardPass_LargeTensor()
        //{
        //    // Arrange
        //    var logger = new ConsoleLogger<float>();
        //    var visualizer = new SimpleVisualizer<float>();//new MockVisualizer();

        //    int inputSize = 1024;
        //    int outputSize = 512;
        //    int batchSize = 1000;

        //    var factory = new NeuralNetworkFactory<float>(logger, visualizer);

        //    var neuralNetwork = factory
        //        .AddDenseLayer(
        //            inputSize: inputSize,
        //            outputSize: outputSize,
        //            activationFunction: ActivationFunctionType.Relu)
        //        .Build();

        //    neuralNetwork.InitializeWeights();

        //    var inputData = new float[batchSize * inputSize];
        //    var inputTensor = new Tensor<float>(inputData, new int[] { batchSize, inputSize });

        //    // Fill input data with random values for testing
        //    Random rand = new Random();
        //    for (int i = 0; i < inputData.Length; i++)
        //    {
        //        inputData[i] = (float)rand.NextDouble();
        //    }

        //    // Act
        //    var startTime = DateTime.Now;
        //    var outputTensor = neuralNetwork.Forward(inputTensor);
        //    var endTime = DateTime.Now;
        //    var duration = endTime - startTime;

        //    // Assert
        //    Assert.IsNotNull(outputTensor);
        //    Assert.AreEqual(batchSize, outputTensor.Shape[0]);
        //    Assert.AreEqual(outputSize, outputTensor.Shape[1]);

        //    // Log performance
        //    logger.Log($"Forward pass with large tensor completed in {duration.TotalSeconds} seconds.");
        //}

        [TestMethod]
        public void Test_NeuralNetworkInitialization_Sigmoid_Xavier()
        {
            // Arrange
         //   var logger = new ConsoleLogger<float>();
            var visualizer = new SimpleVisualizer<float>();//new MockVisualizer();

            var factory = new NeuralNetworkFactory<float>(visualizer);

            var neuralNetwork = factory
                .AddDenseLayer(
                    inputSize: 4,
                    outputSize: 3,
                    activationFunction: ActivationFunctionType.Sigmoid,
                    weightInitializer: InitializerType.Xavier)
                .Build();

            // Act
            neuralNetwork.InitializeWeightsAsync();

            // Assert
            Assert.AreEqual(1, neuralNetwork.Layers.Count);
            Assert.AreEqual(4, neuralNetwork.InputSize);
            Assert.AreEqual(3, neuralNetwork.OutputSize);
            Assert.AreEqual(neuralNetwork.Layers[0].TotalParameters, neuralNetwork.TotalParameters);
            Assert.IsNotNull(neuralNetwork.Layers[0].GetParameters().First());
        }

        [TestMethod]
        public void Test_NeuralNetworkForwardPass_ReLU_He()
        {
            // Arrange
           // var logger = new ConsoleLogger<float>();
            var visualizer = new SimpleVisualizer<float>();//new MockVisualizer();

            var factory = new NeuralNetworkFactory<float>(visualizer);

            var neuralNetwork = factory
                .AddDenseLayer(
                    inputSize: 5,
                    outputSize: 4,
                    activationFunction: ActivationFunctionType.Relu,
                    weightInitializer: InitializerType.He)
                .AddDenseLayer(
                    inputSize: 4,
                    outputSize: 2,
                    activationFunction: ActivationFunctionType.Softmax)
                .Build();

            neuralNetwork.InitializeWeightsAsync();

            var inputData = new float[5] { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f };
            var inputTensor = new Tensor<float>(inputData, new int[] { 1, 5 });

            // Act
            var outputTensor = neuralNetwork.Forward(inputTensor);

            // Assert
            Assert.IsNotNull(outputTensor);
            Assert.AreEqual(1, outputTensor.Shape[0]); // Batch size
            Assert.AreEqual(2, outputTensor.Shape[1]); // Output size
        }

        [TestMethod]
        public void Test_NeuralNetworkInitialization_Tanh_NormalInitializer()
        {
            // Arrange
         //   var logger = new ConsoleLogger<float>();
            var visualizer = new SimpleVisualizer<float>();//new MockVisualizer();

            var factory = new NeuralNetworkFactory<float>(visualizer);

            var neuralNetwork = factory
                .AddDenseLayer(
                    inputSize: 3,
                    outputSize: 3,
                    activationFunction: ActivationFunctionType.Tanh,
                    weightInitializer: InitializerType.Normal)
                .Build();

            neuralNetwork.InitializeWeightsAsync();

            // Assert
            Assert.AreEqual(1, neuralNetwork.Layers.Count);
            Assert.AreEqual(3, neuralNetwork.InputSize);
            Assert.AreEqual(3, neuralNetwork.OutputSize);
        }

        [TestMethod]
        public void Test_NeuralNetworkForwardPass_LeakyReLU_RandomUniform()
        {
            // Arrange
            //var logger = new ConsoleLogger<float>();
            var visualizer = new SimpleVisualizer<float>();//new MockVisualizer();

            var factory = new NeuralNetworkFactory<float>(visualizer);

            var neuralNetwork = factory
                .AddDenseLayer(
                    inputSize: 6,
                    outputSize: 4,
                    activationFunction: ActivationFunctionType.LeakyReLU,
                    activationAlpha: 0.01f,
                    weightInitializer: InitializerType.RandomUniform,
                    weightInitializerMin: -0.5f,
                    weightInitializerMax: 0.5f)
                .Build();

            neuralNetwork.InitializeWeights();

            var inputData = new float[6] { 0.5f, -0.6f, 0.7f, -0.8f, 0.9f, -1.0f };
            var inputTensor = new Tensor<float>(inputData, new int[] { 1, 6 });

            // Act
            var outputTensor = neuralNetwork.Forward(inputTensor);

            // Assert
            Assert.IsNotNull(outputTensor);
            Assert.AreEqual(1, outputTensor.Shape[0]); // Batch size
            Assert.AreEqual(4, outputTensor.Shape[1]); // Output size
        }

        //[TestMethod]
        //public void Test_NeuralNetwork_SaveAndLoad()
        //{
        //    // Arrange
        //    var logger = new ConsoleLogger<float>();
        //    var visualizer = new SimpleVisualizer<float>();//new MockVisualizer();

        //    var factory = new NeuralNetworkFactory<float>(logger, visualizer);

        //    var neuralNetwork = factory
        //        .AddDenseLayer(
        //            inputSize: 4,
        //            outputSize: 3,
        //            activationFunction: ActivationFunctionType.Sigmoid)
        //        .AddDenseLayer(
        //            inputSize: 3,
        //            outputSize: 2,
        //            activationFunction: ActivationFunctionType.Softmax)
        //        .Build();

        //    neuralNetwork.InitializeWeights();

        //    string filePath = "test_neural_network.json";

        //    // Act
        //    neuralNetwork.Save(filePath);

        //    var loadedNeuralNetwork = new NeuralNetwork<float>(logger, visualizer);
        //    loadedNeuralNetwork.Load(filePath);

        //    // Assert
        //    Assert.AreEqual(neuralNetwork.Layers.Count, loadedNeuralNetwork.Layers.Count);
        //    Assert.AreEqual(neuralNetwork.InputSize, loadedNeuralNetwork.InputSize);
        //    Assert.AreEqual(neuralNetwork.OutputSize, loadedNeuralNetwork.OutputSize);
        //    Assert.AreEqual(neuralNetwork.TotalParameters, loadedNeuralNetwork.TotalParameters);

        //    // Cleanup
        //    if (File.Exists(filePath))
        //    {
        //        File.Delete(filePath);
        //    }
        //}

        [TestMethod]
        public void Test_NeuralNetwork_Dispose()
        {
            // Arrange
           // var logger = new ConsoleLogger<float>();
            var visualizer = new SimpleVisualizer<float>();//new MockVisualizer();

            var factory = new NeuralNetworkFactory<float>(visualizer);

            var neuralNetwork = factory
                .AddDenseLayer(
                    inputSize: 10,
                    outputSize: 5,
                    activationFunction: ActivationFunctionType.Relu)
                .Build();

            neuralNetwork.InitializeWeights();

            var inputData = new float[10];
            var inputTensor = new Tensor<float>(inputData, new int[] { 1, 10 });

            neuralNetwork.Forward(inputTensor);

            // Act
            neuralNetwork.Dispose();

            // Assert
            Assert.AreEqual(0, neuralNetwork.Layers.Count);
            Assert.IsNull(neuralNetwork.Input);
            Assert.IsNull(neuralNetwork.Output);
        }

        [TestMethod]
        public void Test_NeuralNetwork_GetNetworkSummary()
        {
            // Arrange
          //  var logger = new ConsoleLogger<float>();
            var visualizer = new SimpleVisualizer<float>();//new MockVisualizer();

            var factory = new NeuralNetworkFactory<float>(visualizer);

            var neuralNetwork = factory
                .AddDenseLayer(
                    inputSize: 8,
                    outputSize: 6,
                    activationFunction: ActivationFunctionType.Tanh)
                .AddDenseLayer(
                    inputSize: 6,
                    outputSize: 4,
                    activationFunction: ActivationFunctionType.Sigmoid)
                .Build();

            // Act
            var summary = neuralNetwork.GetNetworkSummary();

            // Assert
            Assert.IsTrue(summary.Contains("Neural Network Structure:"));
            Assert.IsTrue(summary.Contains("Layer 1:"));
            Assert.IsTrue(summary.Contains("Layer 2:"));
        }
    }
}
