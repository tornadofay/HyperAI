using HyperAI.Core.NeuralNetworks.Factory;
using HyperAI.Visualizations;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperAITest.NeuralNetworks
{
    [TestClass]
    public class NeuralNetworkArenaTest
    {
        [TestMethod]
        public async Task ForwardAsync_WithArena_UsesArenaStorage()
        {
            var visualizer = new SimpleVisualizer<float>();

            using var network = new NeuralNetworkFactory<float>(visualizer)
                .AddDenseLayer(
                    inputSize: 2,
                    outputSize: 2,
                    activationFunction: ActivationFunctionType.Sigmoid,
                    weightInitializer: InitializerType.Xavier)
                .Build();

            await network.InitializeWeightsAsync();

            var input = new Tensor<float>(new[] { 0.1f, 0.2f }, new[] { 1, 2 });
            using var arena = new TensorArena<float>();

            var output = await network.ForwardAsync(input, arena: arena);

            Assert.AreEqual(1, output.Shape[0]);
            Assert.AreEqual(2, output.Shape[1]);
            Assert.IsTrue(arena.StorageCount > 0);

            arena.Dispose();

            Assert.ThrowsException<ObjectDisposedException>(() => output[0, 0]);
        }

        [TestMethod]
        public async Task ForwardAsync_WithoutArena_OutputRemainsAccessible()
        {
            var visualizer = new SimpleVisualizer<float>();

            using var network = new NeuralNetworkFactory<float>(visualizer)
                .AddDenseLayer(
                    inputSize: 2,
                    outputSize: 2,
                    activationFunction: ActivationFunctionType.Sigmoid,
                    weightInitializer: InitializerType.Xavier)
                .Build();

            await network.InitializeWeightsAsync();

            var input = new Tensor<float>(new[] { 0.1f, 0.2f }, new[] { 1, 2 });

            var output = await network.ForwardAsync(input);

            // Layers must not dispose returned outputs.
            Assert.AreEqual(1, output.Shape[0]);
            Assert.AreEqual(2, output.Shape[1]);
            _ = output[0, 0];
            _ = output[0, 1];
        }

        [TestMethod]
        public async Task ForwardAsync_WithArena_DoesNotDisposeLayerParameters()
        {
            var visualizer = new SimpleVisualizer<float>();

            using var network = new NeuralNetworkFactory<float>(visualizer)
                .AddDenseLayer(
                    inputSize: 2,
                    outputSize: 2,
                    activationFunction: ActivationFunctionType.Sigmoid,
                    weightInitializer: InitializerType.Xavier)
                .Build();

            await network.InitializeWeightsAsync();

            var input = new Tensor<float>(new[] { 0.1f, 0.2f }, new[] { 1, 2 });

            using (var arena = new TensorArena<float>())
            {
                _ = await network.ForwardAsync(input, arena: arena);
            }

            // Parameters are owned by layer arenas; a batch/forward arena must not invalidate them.
            var output = await network.ForwardAsync(input);
            _ = output[0, 0];
        }
    }
}
