using HyperAI.Core.Layers;
using HyperAI.Core.NeuralNetworks;
using HyperAI.Visualizations;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperAITest.NeuralNetworks
{
    [TestClass]
    public class NeuralNetworkCheckpointTest
    {
        private class NoopVisualizer : IVisualizer<float>
        {
            public string GetNetworkVisualization(NeuralNetwork<float> network) => string.Empty;
            public string GetLayerVisualization(ILayer<float> layer) => string.Empty;
        }

        [TestMethod]
        public async Task SaveLoad_RoundTrip_PreservesDenseLayerParameters()
        {
            var viz = new NoopVisualizer();
            var net = new NeuralNetwork<float>(viz);
            net.AddLayer(new DenseLayer<float>(2, 3, new ReLUActivation<float>(), new RandomUniformInitializer<float>(-0.5f, 0.5f), new ZeroInitializer<float>(), "d1"));
            net.AddLayer(new DenseLayer<float>(3, 2, new IdentityActivation<float>(), new RandomUniformInitializer<float>(-0.5f, 0.5f), new ZeroInitializer<float>(), "d2"));
            net.InitializeWeights();

            var input = new Tensor<float>(new float[] { 0.2f, -0.4f, 0.1f, 0.3f }, new int[] { 2, 2 });
            var before = await net.ForwardAsync(input.CloneAsTensor());

            string path = Path.Combine(Path.GetTempPath(), $"hyperai_ckpt_{Guid.NewGuid():N}.json");
            try
            {
                await net.SaveAsync(path);

                var net2 = new NeuralNetwork<float>(viz);
                net2.AddLayer(new DenseLayer<float>(2, 3, new ReLUActivation<float>(), new ZeroInitializer<float>(), new ZeroInitializer<float>(), "d1"));
                net2.AddLayer(new DenseLayer<float>(3, 2, new IdentityActivation<float>(), new ZeroInitializer<float>(), new ZeroInitializer<float>(), "d2"));
                net2.InitializeWeights();
                await net2.LoadAsync(path);

                var after = await net2.ForwardAsync(input.CloneAsTensor());
                Assert.AreEqual(before.Shape[0], after.Shape[0]);
                Assert.AreEqual(before.Shape[1], after.Shape[1]);
                for (int i = 0; i < before.Shape[0]; i++)
                    for (int j = 0; j < before.Shape[1]; j++)
                        Assert.AreEqual(before[i, j], after[i, j], 1e-5f, $"Mismatch at ({i},{j})");
            }
            finally
            {
                if (File.Exists(path)) File.Delete(path);
            }
        }

        [TestMethod]
        public async Task SaveLoad_RoundTrip_PreservesBatchNormAndDropout()
        {
            var viz = new NoopVisualizer();
            var net = new NeuralNetwork<float>(viz);
            net.AddLayer(new DenseLayer<float>(2, 3, new IdentityActivation<float>(), new RandomUniformInitializer<float>(-0.5f, 0.5f), new ZeroInitializer<float>(), "d1"));
            net.AddLayer(new StandardBatchNormalizationLayer<float>(3, 0.9f, 1e-5f, true, "bn"));
            net.AddLayer(new DropoutLayer<float>(0.25, "do", null, seed: 7));
            net.AddLayer(new DenseLayer<float>(3, 1, new IdentityActivation<float>(), new RandomUniformInitializer<float>(-0.5f, 0.5f), new ZeroInitializer<float>(), "d2"));
            net.InitializeWeights();
            net.SetTraining(false);

            var input = new Tensor<float>(new float[] { 0.2f, -0.4f, 0.1f, 0.3f, -0.2f, 0.5f }, new int[] { 3, 2 });
            var before = await net.ForwardAsync(input.CloneAsTensor());

            string path = Path.Combine(Path.GetTempPath(), $"hyperai_ckpt_{Guid.NewGuid():N}.json");
            try
            {
                await net.SaveAsync(path);

                var net2 = new NeuralNetwork<float>(viz);
                net2.AddLayer(new DenseLayer<float>(2, 3, new IdentityActivation<float>(), new ZeroInitializer<float>(), new ZeroInitializer<float>(), "d1"));
                net2.AddLayer(new StandardBatchNormalizationLayer<float>(3, 0.9f, 1e-5f, true, "bn"));
                net2.AddLayer(new DropoutLayer<float>(0.25, "do", null, seed: 7));
                net2.AddLayer(new DenseLayer<float>(3, 1, new IdentityActivation<float>(), new ZeroInitializer<float>(), new ZeroInitializer<float>(), "d2"));
                net2.InitializeWeights();
                net2.SetTraining(false);
                await net2.LoadAsync(path);

                var after = await net2.ForwardAsync(input.CloneAsTensor());
                for (int i = 0; i < before.Shape[0]; i++)
                    for (int j = 0; j < before.Shape[1]; j++)
                        Assert.AreEqual(before[i, j], after[i, j], 1e-5f, $"Mismatch at ({i},{j})");
            }
            finally
            {
                if (File.Exists(path)) File.Delete(path);
            }
        }
    }
}
