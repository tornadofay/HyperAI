using HyperAI.Core.NeuralNetworks;
using HyperAI.Core.NeuralNetworks.Factory;
using HyperAI.Core.Trainings.Evaluators;
using HyperAI.Core.Trainings.Trainers;
using HyperAI.Visualizations;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperAITest.Trainings
{
    [TestClass]
    public class BatchArenaTest
    {
        [TestMethod]
        public async Task Trainer_SerialBatches_DisposeBatchArenaAllocations()
        {
            using var network = BuildNetwork();
            var loss = new ArenaProbeLoss();
            var trainer = new Trainer<float>(
                network,
                loss,
                new SGDOptimizer<float>(0.05f),
                epochs: 1,
                batchSize: 2)
            {
                UseBatchArena = true
            };

            var data = new Tensor<float>(new[] { 0f, 1f, 1f, 0f, 0f, 0f, 1f, 1f }, new[] { 4, 2 });
            var labels = new Tensor<float>(new[] { 0f, 1f, 0f, 1f }, new[] { 4, 1 });

            await trainer.TrainAsync(data, labels);

            Assert.IsTrue(loss.Markers.Count >= 2);
            AssertMarkersWereArenaBacked(loss);
        }

        [TestMethod]
        public async Task Trainer_WithAdamOptimizer_WorksWithBatchArenaAcrossBatches()
        {
            using var network = BuildNetwork();
            var loss = new MeanSquaredError<float>();
            var trainer = new Trainer<float>(
                network,
                loss,
                new AdamOptimizer<float>(0.01f, 0.9f, 0.999f),
                epochs: 2,
                batchSize: 2)
            {
                UseBatchArena = true
            };

            var data = new Tensor<float>(new[] { 0f, 1f, 1f, 0f, 0f, 0f, 1f, 1f }, new[] { 4, 2 });
            var labels = new Tensor<float>(new[] { 0f, 1f, 0f, 1f }, new[] { 4, 1 });

            await trainer.TrainAsync(data, labels);
        }

        [TestMethod]
        public async Task Trainer_WithCachedCrossEntropyLoss_WorksWithBatchArena()
        {
            using var network = new NeuralNetworkFactory<float>(new SimpleVisualizer<float>())
                .AddDenseLayer(
                    inputSize: 2,
                    outputSize: 2,
                    activationFunction: ActivationFunctionType.Identity,
                    weightInitializer: InitializerType.Xavier)
                .Build();
            using var loss = new CrossEntropyLoss<float>();
            var trainer = new Trainer<float>(
                network,
                loss,
                new SGDOptimizer<float>(0.05f),
                epochs: 1,
                batchSize: 2)
            {
                UseBatchArena = true
            };

            var data = new Tensor<float>(new[] { 0f, 1f, 1f, 0f, 0f, 0f, 1f, 1f }, new[] { 4, 2 });
            var labels = new Tensor<float>(
                new[] { 1f, 0f, 0f, 1f, 1f, 0f, 0f, 1f },
                new[] { 4, 2 });

            await trainer.TrainAsync(data, labels);
        }

        [TestMethod]
        public async Task Evaluator_SerialBatches_DisposeBatchArenaAllocations()
        {
            using var network = BuildNetwork();
            await network.InitializeWeightsAsync();

            var loss = new ArenaProbeLoss();
            var evaluator = new Evaluator<float>(network, batchSize: 2)
            {
                UseBatchArena = true
            };

            var data = new Tensor<float>(new[] { 0f, 1f, 1f, 0f, 0f, 0f, 1f, 1f }, new[] { 4, 2 });
            var labels = new Tensor<float>(new[] { 0f, 1f, 0f, 1f }, new[] { 4, 1 });

            float lossValue = await evaluator.EvaluateAsync(data, labels, loss);

            Assert.IsTrue(float.IsFinite(lossValue));
            Assert.IsTrue(loss.Markers.Count >= 2);
            AssertMarkersWereArenaBacked(loss);
        }

        private static NeuralNetwork<float> BuildNetwork()
        {
            return new NeuralNetworkFactory<float>(new SimpleVisualizer<float>())
                .AddDenseLayer(
                    inputSize: 2,
                    outputSize: 1,
                    activationFunction: ActivationFunctionType.Sigmoid,
                    weightInitializer: InitializerType.Xavier)
                .Build();
        }

        private static void AssertMarkersWereArenaBacked(ArenaProbeLoss loss)
        {
            foreach (var marker in loss.Markers)
            {
                Assert.ThrowsException<ObjectDisposedException>(() => _ = marker[0]);
            }
        }

        private sealed class ArenaProbeLoss : ILossFunction<float>
        {
            private readonly MeanSquaredError<float> _inner = new();

            public List<Tensor<float>> Markers { get; } = new();

            public float ComputeLoss(Tensor<float> predicted, Tensor<float> target, bool fromLogits = true)
            {
                Markers.Add(new Tensor<float>(1, 1));
                return _inner.ComputeLoss(predicted, target, fromLogits);
            }

            public Tensor<float> ComputeGradient(Tensor<float> predicted, Tensor<float> target, bool fromLogits = true)
            {
                Markers.Add(new Tensor<float>(1, 1));
                return _inner.ComputeGradient(predicted, target, fromLogits);
            }
        }
    }
}
