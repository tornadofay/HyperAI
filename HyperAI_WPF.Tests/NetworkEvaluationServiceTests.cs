using System.IO;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;
using Microsoft.Extensions.Logging;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class NetworkEvaluationServiceTests
{
    [TestMethod]
    public async Task EvaluateAsync_LoadsSavedWeightsAndScoresConfiguredDataset()
    {
        using var temp = new TempDirectory();
        var config = CreateXorConfig();
        var weightsPath = Path.Combine(temp.Path, "weights.json");

        using (var loggerFactory = LoggerFactory.Create(_ => { }))
        using (var network = NetworkBuilderService.Build(loggerFactory, config))
        {
            await network.InitializeWeightsAsync();
            await network.SaveAsync(weightsPath);
        }

        var result = await NetworkEvaluationService.EvaluateAsync(config, weightsPath);

        Assert.AreEqual("XOR", result.DatasetName);
        Assert.AreEqual(4, result.TotalSamples);
        Assert.AreEqual(4, result.Predictions.Count);
        Assert.IsTrue(result.Loss >= 0f);
        Assert.IsTrue(result.Accuracy is >= 0f and <= 1f);
        Assert.AreEqual(result.Correct, (int)Math.Round(result.Accuracy * result.TotalSamples));
        StringAssert.Contains(result.Summary, "Validation loss:");
        StringAssert.Contains(result.Summary, "Accuracy:");
        StringAssert.Contains(result.Summary, Path.GetFileName(weightsPath));
    }

    [TestMethod]
    public async Task EvaluateAsync_MissingWeightsFile_ThrowsFileNotFound()
    {
        using var temp = new TempDirectory();

        try
        {
            await NetworkEvaluationService.EvaluateAsync(CreateXorConfig(), Path.Combine(temp.Path, "missing.json"));
            Assert.Fail("Expected FileNotFoundException.");
        }
        catch (FileNotFoundException)
        {
            // expected
        }
    }

    private static UiRunConfig CreateXorConfig() => new()
    {
        Dataset = "XOR",
        Loss = "BinaryCrossEntropy",
        Optimizer = "SGD",
        LearningRate = 0.1f,
        Layers =
        [
            new LayerRow("Dense", 2, 8, "Tanh", "Xavier"),
            new LayerRow("Dense", 8, 1, "Sigmoid", "Xavier")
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
