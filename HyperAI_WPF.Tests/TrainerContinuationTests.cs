using System.IO;
using System.Text.Json;
using HyperAI.Core.NeuralNetworks;
using HyperAI.Core.Trainings.Evaluators;
using HyperAI.Core.Trainings.Trainers;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;
using Microsoft.Extensions.Logging;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class TrainerContinuationTests
{
    [TestMethod]
    public async Task SkipWeightInitialization_KeepsLoadedWeightsDuringTraining()
    {
        using var temp = new TempDirectory();
        using var loggerFactory = LoggerFactory.Create(_ => { });
        var config = CreateXorConfig();
        var data = DatasetFactory.Build(config);
        var loss = NetworkBuilderService.BuildLoss(config);
        var optimizer = NetworkBuilderService.BuildOptimizer(config);

        var baselinePath = Path.Combine(temp.Path, "baseline.json");
        using (var baseline = BuildNetwork(loggerFactory, config))
        {
            await baseline.InitializeWeightsAsync();
            await baseline.SaveAsync(baselinePath);
        }
        var baselineWeights = ReadFirstLayerWeights(baselinePath);

        var resumedPath = Path.Combine(temp.Path, "resumed.json");
        using (var resumed = BuildNetwork(loggerFactory, config))
        {
            await resumed.LoadAsync(baselinePath);
            var trainer = CreateTrainer(loggerFactory, resumed, loss, optimizer);
            trainer.SkipWeightInitialization = true;

            await trainer.TrainAsync(data.TrainData, data.TrainLabels, data.ValData, data.ValLabels, CancellationToken.None);
            await resumed.SaveAsync(resumedPath);
        }

        var resumedWeights = ReadFirstLayerWeights(resumedPath);
        CollectionAssert.AreEqual(baselineWeights, resumedWeights, "Continuing must not reinitialize the loaded weights.");

        var restartedPath = Path.Combine(temp.Path, "restarted.json");
        using (var restarted = BuildNetwork(loggerFactory, config))
        {
            var trainer = CreateTrainer(loggerFactory, restarted, loss, optimizer);
            trainer.SkipWeightInitialization = false;

            await trainer.TrainAsync(data.TrainData, data.TrainLabels, data.ValData, data.ValLabels, CancellationToken.None);
            await restarted.SaveAsync(restartedPath);
        }

        var restartedWeights = ReadFirstLayerWeights(restartedPath);
        CollectionAssert.AreNotEqual(baselineWeights, restartedWeights, "A normal run should initialize fresh weights.");
    }

    private static Trainer<float> CreateTrainer(
        ILoggerFactory loggerFactory,
        NeuralNetwork<float> network,
        HyperMath.src.Core.LossFunctions.ILossFunction<float> loss,
        HyperMath.src.Core.Optimizers.IOptimizer<float> optimizer)
    {
        return new Trainer<float>(
            network,
            loss,
            optimizer,
            loggerFactory.CreateLogger<Trainer<float>>(),
            epochs: 1,
            batchSize: 4,
            regularization: null,
            learningRateScheduler: null,
            loggerFactory.CreateLogger<Evaluator<float>>());
    }

    private static NeuralNetwork<float> BuildNetwork(ILoggerFactory loggerFactory, UiRunConfig config)
        => NetworkBuilderService.Build(loggerFactory, config);

    private static double[] ReadFirstLayerWeights(string path)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        return document.RootElement
            .GetProperty("LayersData")[0]
            .GetProperty("Weights")
            .EnumerateArray()
            .Select(value => value.GetDouble())
            .ToArray();
    }

    private static UiRunConfig CreateXorConfig() => new()
    {
        Dataset = "XOR",
        Loss = "BinaryCrossEntropy",
        Optimizer = "SGD",
        LearningRate = 0f,
        Layers =
        [
            new LayerRow("Dense", 2, 4, "Tanh", "Xavier"),
            new LayerRow("Dense", 4, 1, "Sigmoid", "Xavier")
        ]
    };

    private sealed class TempDirectory : IDisposable
    {
        public string Path { get; }

        public TempDirectory()
        {
            Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Path);
        }

        public void Dispose()
        {
            try { Directory.Delete(Path, recursive: true); } catch { }
        }
    }
}
