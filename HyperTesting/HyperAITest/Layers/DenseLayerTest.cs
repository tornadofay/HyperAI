using HyperAI.Core.Layers;
using HyperAI.Loggings;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Tensor;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace HyperTesting.HyperAITest.Layers
{
    [TestClass]
    public class DenseLayerTest
    {

        [TestMethod]
        public void Test_Initialization()
        {
            // Arrange
            int inputSize = 4;
            int outputSize = 3;
            var activation = new IdentityActivation<float>();
            var weightInitializer = new RandomUniformInitializer<float>(-0.1f, 0.1f);
            var biasInitializer = new ZeroInitializer<float>();

            // Act
            var layer = new DenseLayer<float>(
                inputSize,
                outputSize,
                activation,
                weightInitializer,
                biasInitializer,
                name: "TestDenseLayer",
                logger: null
            );
            layer.Initialize();

            // Assert
            Assert.AreEqual(inputSize, layer.NumInputs);
            Assert.AreEqual(outputSize, layer.NumOutputs);
            Assert.AreEqual(inputSize * outputSize + outputSize, layer.TotalParameters);
            Assert.IsNotNull(layer.Weights);
            Assert.IsNotNull(layer.Biases);
            Assert.IsNotNull(layer.Gradients);
            Assert.IsNotNull(layer.GradBiases);
            Assert.IsInstanceOfType(layer.Activation, typeof(IdentityActivation<float>));
            Assert.AreEqual("TestDenseLayer", layer.Name);
        }

        [TestMethod]
        public void Test_ForwardPass()
        {
            // Arrange
            int inputSize = 2;
            int outputSize = 2;
            var activation = new IdentityActivation<float>();
            var layer = new DenseLayer<float>(inputSize, outputSize, activation);
            layer.Initialize();

            float[,] inputDataArray = new float[,] { { 1.0f, 2.0f } }; // Shape [1, 2]
            var inputData = inputDataArray.Cast<float>().ToArray();
            var inputTensor = new Tensor<float>(inputData, new int[] { 1, 2 });

            // Act
            var outputTensor = layer.Forward(inputTensor);

            // Assert
            Assert.IsNotNull(outputTensor);
            Assert.AreEqual(1, outputTensor.Shape[0]); // Batch size
            Assert.AreEqual(outputSize, outputTensor.Shape[1]);

            // Verify output values (since activation is identity)
            var expectedOutput = inputTensor.MatMul(layer.Weights).Add(layer.Biases);
            CollectionAssert.AreEqual(expectedOutput.Data, outputTensor.Data);
        }

        [TestMethod]
        public void Test_BackwardPass()
        {
            // Arrange
            int inputSize = 2;
            int outputSize = 2;
            var activation = new IdentityActivation<float>();
            var layer = new DenseLayer<float>(inputSize, outputSize, activation);
            layer.Initialize();

            float[,] inputDataArray = new float[,] { { 1.0f, 2.0f } }; // Shape [1, 2]
            var inputData = inputDataArray.Cast<float>().ToArray();
            var inputTensor = new Tensor<float>(inputData, new int[] { 1, 2 });

            float[,] outputGradientDataArray = new float[,] { { 0.1f, 0.2f } }; // Shape [1, 2]
            var outputGradientData = outputGradientDataArray.Cast<float>().ToArray();
            var outputGradient = new Tensor<float>(outputGradientData, new int[] { 1, 2 });

            // Perform forward pass
            var outputTensor = layer.Forward(inputTensor);

            // Act
            var inputGradient = layer.Backward(outputGradient);

            // Assert
            Assert.IsNotNull(inputGradient);
            Assert.AreEqual(inputTensor.Shape[0], inputGradient.Shape[0]);
            Assert.AreEqual(inputSize, inputGradient.Shape[1]);

            // Check if gradients are computed (non-zero)
            Assert.IsTrue(layer.Gradients.Data.Take(layer.Gradients.TotalSize).Any(g => g != 0.0f));
            Assert.IsTrue(layer.GradBiases.Data.Take(layer.GradBiases.TotalSize).Any(g => g != 0.0f));
        }

        [TestMethod]
        public void Test_UpdateWeights()
        {
            // Arrange
            int inputSize = 2;
            int outputSize = 2;
            var activation = new IdentityActivation<float>();
            var layer = new DenseLayer<float>(inputSize, outputSize, activation);
            layer.Initialize();

            // Simulate some gradients
            layer.Gradients.Fill(0.1f);
            layer.GradBiases.Fill(0.1f);

            var optimizer = new SGDOptimizer<float>(learningRate: 0.01f);

            // Get weights and biases before update
            var weightsBefore = layer.Weights.Clone() as Tensor<float>;
            var biasesBefore = layer.Biases.Clone() as Tensor<float>;

            // Act
            layer.UpdateWeights(optimizer);

            // Assert
            // Weights and biases should have been updated
            Assert.IsFalse(layer.Weights.Equals(weightsBefore));
            Assert.IsFalse(layer.Biases.Equals(biasesBefore));
        }

        [TestMethod]
        public void Test_ClearGradients()
        {
            // Arrange
            int inputSize = 2;
            int outputSize = 2;
            var activation = new IdentityActivation<float>();
            var layer = new DenseLayer<float>(inputSize, outputSize, activation);
            layer.Initialize();

            // Simulate some gradients
            layer.Gradients.Fill(0.5f);
            layer.GradBiases.Fill(0.5f);

            // Act
            layer.ClearGradients();

            // Assert
            // Gradients should be zero
            Assert.IsTrue(layer.Gradients.Data.Take(layer.Gradients.TotalSize).All(g => g == 0.0f));
            Assert.IsTrue(layer.GradBiases.Data.Take(layer.GradBiases.TotalSize).All(g => g == 0.0f));
        }

        [TestMethod]
        public void Test_Dispose()
        {
            // Arrange
            int inputSize = 2;
            int outputSize = 2;
            var activation = new IdentityActivation<float>();
            var layer = new DenseLayer<float>(inputSize, outputSize, activation);
            layer.Initialize();

            // Act
            layer.Dispose();

            // Assert
            Assert.IsNull(layer.Weights);
            Assert.IsNull(layer.Biases);
            Assert.IsNull(layer.Gradients);
            Assert.IsNull(layer.GradBiases);
            Assert.IsNull(layer.Input);
            Assert.IsNull(layer.Output);
        }

        //[TestMethod]
        //public void Test_LoadAndGetLayerData()
        //{
        //    // Arrange
        //    int inputSize = 2;
        //    int outputSize = 2;
        //    var activation = new IdentityActivation<float>();
        //    var layer = new DenseLayer<float>(inputSize, outputSize, activation);
        //    layer.Initialize();

        //    // Modify weights and biases
        //    layer.Weights.Fill(1.0f);
        //    layer.Biases.Fill(0.5f);

        //    // Act
        //    var layerData = layer.GetLayerData();

        //    // Create a new layer and load data
        //    var newLayer = new DenseLayer<float>(inputSize, outputSize, activation);
        //    newLayer.LoadLayerData(layerData);

        //    // Assert
        //    Assert.IsTrue(layer.Weights.Equals(newLayer.Weights));
        //    Assert.IsTrue(layer.Biases.Equals(newLayer.Biases));
        //    Assert.AreEqual(layer.Name, newLayer.Name);
        //    Assert.AreEqual(layer.NumInputs, newLayer.NumInputs);
        //    Assert.AreEqual(layer.NumOutputs, newLayer.NumOutputs);
        //    Assert.IsInstanceOfType(newLayer.Activation, typeof(IdentityActivation<float>));
        //}

        [TestMethod]
        public void Test_GetSummary()
        {
            // Arrange
            int inputSize = 3;
            int outputSize = 2;
            var activation = new IdentityActivation<float>();
            var layer = new DenseLayer<float>(inputSize, outputSize, activation, name: "MyDenseLayer");
            layer.Initialize();

            // Act
            var summary = layer.GetSummary();

            // Assert
            Assert.IsTrue(summary.Contains($"\tName: {layer.Name}"));
            Assert.IsTrue(summary.Contains("\tType: Dense Layer"));
            Assert.IsTrue(summary.Contains($"\tInput Shape: [{layer.NumInputs}]"));
            Assert.IsTrue(summary.Contains($"\tOutput Shape: [{layer.NumOutputs}]"));
            Assert.IsTrue(summary.Contains($"\tActivation: {activation.GetType().Name}"));
            Assert.IsTrue(summary.Contains($"\tParameters: {layer.TotalParameters}"));
        }

        //[TestMethod]
        //public void Test_Initialization()
        //{
        //    // Arrange
        //    int inputSize = 4;
        //    int outputSize = 3;
        //    var activation = new ReLUActivation<float>();
        //    var weightInitializer = new RandomUniformInitializer<float>(float.CreateChecked(-0.1), float.CreateChecked(0.1));
        //    var biasInitializer = new ZeroInitializer<float>();

        //    // Act
        //    var layer = new DenseLayer<float>(inputSize, outputSize, activation, weightInitializer, biasInitializer);

        //    // Assert
        //    Assert.AreEqual(inputSize, layer.NumInputs);
        //    Assert.AreEqual(outputSize, layer.NumOutputs);
        //    Assert.AreEqual(inputSize * outputSize + outputSize, layer.TotalParameters);
        //    Assert.IsNotNull(layer.Weights);
        //    Assert.IsNotNull(layer.Biases);
        //    Assert.IsNotNull(layer.Gradients);
        //    Assert.IsNotNull(layer.GradBiases);
        //    Assert.IsInstanceOfType(layer.Activation, typeof(ReLUActivation<float>));
        //    Assert.AreEqual($"DenseLayer_{layer.Name.Split('_')[1]}", layer.Name);
        //}

        //[TestMethod]
        //public void Test_ForwardPass()
        //{
        //    // Arrange
        //    int inputSize = 2;
        //    int outputSize = 2;
        //    var activation = new IdentityActivation<float>(); // For testing purposes
        //    var layer = new DenseLayer<float>(inputSize, outputSize, activation);
        //    layer.Initialize();

        //    var inputData = new float[,] { { float.CreateChecked(1), float.CreateChecked(2) } };
        //    var inputTensor = new Tensor<float>(inputData);

        //    // Act
        //    var outputTensor = layer.Forward(inputTensor);

        //    // Assert
        //    Assert.IsNotNull(outputTensor);
        //    Assert.AreEqual(1, outputTensor.Shape[0]); // Batch size
        //    Assert.AreEqual(outputSize, outputTensor.Shape[1]);
        //}

        //[TestMethod]
        //public void Test_BackwardPass()
        //{
        //    // Arrange
        //    int inputSize = 2;
        //    int outputSize = 2;
        //    var activation = new IdentityActivation<float>();
        //    var layer = new DenseLayer<float>(inputSize, outputSize, activation);
        //    layer.Initialize();

        //    var inputData = new float[,] { { float.CreateChecked(1), float.CreateChecked(2) } };
        //    var inputTensor = new Tensor<float>(inputData);

        //    var outputGradientData = new float[,] { { float.CreateChecked(0.1), float.CreateChecked(0.2) } };
        //    var outputGradient = new Tensor<float>(outputGradientData);

        //    // Perform forward pass
        //    var outputTensor = layer.Forward(inputTensor);

        //    // Act
        //    var inputGradient = layer.Backward(outputGradient);

        //    // Assert
        //    Assert.IsNotNull(inputGradient);
        //    Assert.AreEqual(inputTensor.Shape[0], inputGradient.Shape[0]);
        //    Assert.AreEqual(inputSize, inputGradient.Shape[1]);

        //    // Ensure gradients are accumulated
        //    CollectionAssert.AllItemsAreNotNull(layer.Gradients.Data);
        //    CollectionAssert.AllItemsAreNotNull(layer.GradBiases.Data);
        //}

        //[TestMethod]
        //public void Test_UpdateWeights()
        //{
        //    // Arrange
        //    int inputSize = 2;
        //    int outputSize = 2;
        //    var activation = new IdentityActivation<float>();
        //    var layer = new DenseLayer<float>(inputSize, outputSize, activation);
        //    layer.Initialize();

        //    // Simulate some gradients
        //    layer.Gradients.Fill(float.CreateChecked(0.1));
        //    layer.GradBiases.Fill(float.CreateChecked(0.1));

        //    var optimizer = new SGDOptimizer<float>(learningRate: float.CreateChecked(0.01));

        //    // Get weights and biases before update
        //    var weightsBefore = layer.Weights.Clone() as Tensor<float>;
        //    var biasesBefore = layer.Biases.Clone() as Tensor<float>;

        //    // Act
        //    layer.UpdateWeights(optimizer);

        //    // Assert
        //    // Weights and biases should have been updated
        //    Assert.IsFalse(layer.Weights.Equals(weightsBefore));
        //    Assert.IsFalse(layer.Biases.Equals(biasesBefore));
        //}

        //[TestMethod]
        //public void Test_ClearGradients()
        //{
        //    // Arrange
        //    int inputSize = 2;
        //    int outputSize = 2;
        //    var activation = new IdentityActivation<float>();
        //    var layer = new DenseLayer<float>(inputSize, outputSize, activation);
        //    layer.Initialize();

        //    // Simulate some gradients
        //    layer.Gradients.Fill(float.CreateChecked(0.5));
        //    layer.GradBiases.Fill(float.CreateChecked(0.5));

        //    // Act
        //    layer.ClearGradients();

        //    // Assert
        //    // Gradients should be zero
        //    foreach (var value in layer.Gradients.Data.Take(layer.Gradients.TotalSize))
        //    {
        //        Assert.AreEqual(0.0f, value);
        //    }
        //    foreach (var value in layer.GradBiases.Data.Take(layer.GradBiases.TotalSize))
        //    {
        //        Assert.AreEqual(0.0f, value);
        //    }
        //}

        //[TestMethod]
        //public void Test_Dispose()
        //{
        //    // Arrange
        //    int inputSize = 2;
        //    int outputSize = 2;
        //    var activation = new IdentityActivation<float>();
        //    var layer = new DenseLayer<float>(inputSize, outputSize, activation);
        //    layer.Initialize();

        //    // Act
        //    layer.Dispose();

        //    // Assert
        //    Assert.IsNull(layer.Weights);
        //    Assert.IsNull(layer.Biases);
        //    Assert.IsNull(layer.Gradients);
        //    Assert.IsNull(layer.GradBiases);
        //    Assert.IsNull(layer.Input);
        //    Assert.IsNull(layer.Output);
        //}

        //[TestMethod]
        //public void Test_LoadAndGetLayerData()
        //{
        //    // Arrange
        //    int inputSize = 2;
        //    int outputSize = 2;
        //    var activation = new IdentityActivation<float>();
        //    var layer = new DenseLayer<float>(inputSize, outputSize, activation);
        //    layer.Initialize();

        //    // Modify weights and biases
        //    layer.Weights.Fill(float.CreateChecked(1.0));
        //    layer.Biases.Fill(float.CreateChecked(0.5));

        //    // Act
        //    var layerData = layer.GetLayerData();

        //    // Create a new layer and load data
        //    var newLayer = new DenseLayer<float>(inputSize, outputSize, activation);
        //    newLayer.LoadLayerData(layerData);

        //    // Assert
        //    Assert.IsTrue(layer.Weights.Equals(newLayer.Weights));
        //    Assert.IsTrue(layer.Biases.Equals(newLayer.Biases));
        //    Assert.AreEqual(layer.Name, newLayer.Name);
        //    Assert.AreEqual(layer.NumInputs, newLayer.NumInputs);
        //    Assert.AreEqual(layer.NumOutputs, newLayer.NumOutputs);
        //    Assert.IsInstanceOfType(newLayer.Activation, typeof(IdentityActivation<float>));
        //}

        //[TestMethod]
        //public void Test_GetSummary()
        //{
        //    // Arrange
        //    int inputSize = 3;
        //    int outputSize = 2;
        //    var activation = new SigmoidActivation<float>();
        //    var layer = new DenseLayer<float>(inputSize, outputSize, activation);
        //    layer.Initialize();

        //    // Act
        //    var summary = layer.GetSummary();

        //    // Assert
        //    Assert.IsTrue(summary.Contains($"Name: {layer.Name}"));
        //    Assert.IsTrue(summary.Contains("Type: Dense Layer"));
        //    Assert.IsTrue(summary.Contains($"Input Shape: [{layer.NumInputs}]"));
        //    Assert.IsTrue(summary.Contains($"Output Shape: [{layer.NumOutputs}]"));
        //    Assert.IsTrue(summary.Contains($"Activation: {activation.GetType().Name}"));
        //    Assert.IsTrue(summary.Contains($"Parameters: {layer.TotalParameters}"));
        //}
    }
}
