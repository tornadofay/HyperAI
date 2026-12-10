using System.IO;
using System.Text.Json;
using HyperAI_WPF.Models;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class ResultsViewModelTests
{
    [TestMethod]
    public void CanExport_OnlyAfterCompletedResult()
    {
        var vm = new ResultsViewModel();

        Assert.IsFalse(vm.CanExport);

        vm.StartRun(CreateUiConfig());
        Assert.IsFalse(vm.CanExport);
        Assert.IsNotNull(vm.LastRunConfig);
        Assert.IsNull(vm.LastResult);

        vm.SetResult(CreateUiConfig(), CreateResult());
        Assert.IsTrue(vm.CanExport);
    }

    [TestMethod]
    public void StartRun_ResetsPreviousResultButRetainsRunConfig()
    {
        var vm = new ResultsViewModel();
        var config = CreateUiConfig();
        vm.SetResult(config, CreateResult());

        var nextConfig = CreateUiConfig();
        nextConfig.Dataset = "XOR";
        vm.StartRun(nextConfig);

        Assert.IsFalse(vm.CanExport);
        Assert.IsNull(vm.LastResult);
        Assert.AreSame(nextConfig, vm.LastRunConfig);
    }

    [TestMethod]
    public void Clear_RemovesResultAndConfig()
    {
        var vm = new ResultsViewModel();
        vm.SetResult(CreateUiConfig(), CreateResult());

        vm.Clear();

        Assert.IsFalse(vm.CanExport);
        Assert.IsNull(vm.LastResult);
        Assert.IsNull(vm.LastRunConfig);
    }

    [TestMethod]
    public void BuildExportPayload_PreservesOriginalShapeAndValues()
    {
        var config = CreateUiConfig();
        var result = CreateResult() with { ValidationLoss = 0.123456f, Accuracy = 0.875f, Summary = "network summary" };
        var predictions = CreatePredictions();
        var timestamp = new DateTime(2024, 1, 2, 12, 34, 56, 789, DateTimeKind.Local);

        var payload = ResultsViewModel.BuildExportPayload(config, result, predictions, timestamp);

        Assert.AreEqual(timestamp.ToString("o"), payload.exportedAt);
        Assert.AreSame(config, payload.config);
        Assert.AreEqual(0.123456f, payload.result.ValidationLoss);
        Assert.AreEqual(0.875f, payload.result.Accuracy);
        Assert.AreEqual("network summary", payload.result.Summary);
        Assert.AreEqual(4, payload.predictionSummary.total);
        Assert.AreEqual(3, payload.predictionSummary.correct);
        Assert.AreEqual(1, payload.predictionSummary.wrong);
        StringAssert.Contains(payload.predictionSummary.confusionMatrix, "Confusion matrix (rows=actual, cols=predicted):");
    }

    [TestMethod]
    public void BuildExportPayload_NullConfig_IsAllowedWhenResultExists()
    {
        var payload = ResultsViewModel.BuildExportPayload(config: null, CreateResult(), predictions: [], exportedAt: DateTime.Now);

        Assert.IsNull(payload.config);
        Assert.AreEqual(0, payload.predictionSummary.total);
        Assert.AreEqual(0, payload.predictionSummary.correct);
        Assert.AreEqual(0, payload.predictionSummary.wrong);
        Assert.AreEqual("No prediction data.", payload.predictionSummary.confusionMatrix);
    }

    [TestMethod]
    public void BuildExportPayload_UsesOriginalConfusionMatrixAndCorrectness()
    {
        var predictions = CreatePredictions();

        var payload = ResultsViewModel.BuildExportPayload(CreateUiConfig(), CreateResult(), predictions, DateTime.Now);

        Assert.AreEqual(4, payload.predictionSummary.total);
        Assert.AreEqual(3, payload.predictionSummary.correct);
        Assert.AreEqual(1, payload.predictionSummary.wrong);
        // From CreatePredictions: L0/P0 correct, L0/P1 wrong, L1/P1 correct, L1/P1 correct.
        var a0 = "A0".PadRight(14) + 1.ToString().PadLeft(8) + 1.ToString().PadLeft(8);
        var a1 = "A1".PadRight(14) + 0.ToString().PadLeft(8) + 2.ToString().PadLeft(8);
        StringAssert.Contains(payload.predictionSummary.confusionMatrix, a0);
        StringAssert.Contains(payload.predictionSummary.confusionMatrix, a1);
    }

    [TestMethod]
    public void SerializeExport_WritesIndentedJsonWithOriginalPropertyNames()
    {
        var payload = ResultsViewModel.BuildExportPayload(
            CreateUiConfig(),
            CreateResult() with { ValidationLoss = 0.5f, Accuracy = 0.75f, Summary = "summary" },
            CreatePredictions(),
            new DateTime(2024, 1, 2, 3, 4, 5, DateTimeKind.Utc));

        var json = ResultsViewModel.SerializeExport(payload);

        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        Assert.IsTrue(root.TryGetProperty("exportedAt", out _));
        Assert.IsTrue(root.TryGetProperty("config", out _));
        Assert.IsTrue(root.TryGetProperty("result", out var result));
        Assert.IsTrue(root.TryGetProperty("predictionSummary", out var predictionSummary));

        Assert.IsTrue(result.TryGetProperty("ValidationLoss", out var validationLoss));
        Assert.IsTrue(result.TryGetProperty("Accuracy", out var accuracy));
        Assert.IsTrue(result.TryGetProperty("Summary", out var summary));
        Assert.AreEqual(0.5f, validationLoss.GetSingle());
        Assert.AreEqual(0.75f, accuracy.GetSingle());
        Assert.AreEqual("summary", summary.GetString());

        Assert.IsTrue(predictionSummary.TryGetProperty("total", out _));
        Assert.IsTrue(predictionSummary.TryGetProperty("correct", out _));
        Assert.IsTrue(predictionSummary.TryGetProperty("wrong", out _));
        Assert.IsTrue(predictionSummary.TryGetProperty("confusionMatrix", out _));
        StringAssert.Contains(json, Environment.NewLine);
    }

    [TestMethod]
    public void SerializeExport_ConfigUsesOriginalUiRunConfigPropertyNames()
    {
        var payload = ResultsViewModel.BuildExportPayload(CreateUiConfig(), CreateResult(), [], DateTime.Now);

        var json = ResultsViewModel.SerializeExport(payload);

        StringAssert.Contains(json, "\"Dataset\"");
        StringAssert.Contains(json, "\"SpiralClasses\"");
        StringAssert.Contains(json, "\"ValidationSplit\"");
        StringAssert.Contains(json, "\"Layers\"");
    }

    [TestMethod]
    public void BuildExportPayload_RequiresResultWhenUsingInstanceMethod()
    {
        var vm = new ResultsViewModel();

        Assert.ThrowsException<InvalidOperationException>(() => vm.BuildExportPayload([]));
    }

    [TestMethod]
    public void BuildExportPayload_UsesCompletedResultConfigAndProgressPredictions()
    {
        var vm = new ResultsViewModel();
        var config = CreateUiConfig();
        var result = CreateResult() with { ValidationLoss = 0.25f, Accuracy = 0.5f, Summary = "saved" };
        var predictions = CreatePredictions();
        vm.SetResult(config, result);

        var payload = vm.BuildExportPayload(predictions, exportedAt: DateTime.Now);

        Assert.AreSame(config, payload.config);
        Assert.AreEqual(0.25f, payload.result.ValidationLoss);
        Assert.AreEqual(0.5f, payload.result.Accuracy);
        Assert.AreEqual("saved", payload.result.Summary);
        Assert.AreEqual(4, payload.predictionSummary.total);
    }

    [TestMethod]
    public void SaveExport_WritesOriginalIndentedJsonReport()
    {
        var tempDir = Path.Combine(Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        var path = Path.Combine(tempDir, "hyperai-run-result.json");
        try
        {
            var vm = new ResultsViewModel();
            vm.SetResult(CreateUiConfig(), CreateResult() with { ValidationLoss = 0.1f, Accuracy = 0.9f, Summary = "x" });

            vm.SaveExport(path, CreatePredictions(), new DateTime(2024, 1, 1, 0, 0, 0, DateTimeKind.Utc));

            Assert.IsTrue(File.Exists(path));
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            var root = doc.RootElement;
            Assert.AreEqual(0.1f, root.GetProperty("result").GetProperty("ValidationLoss").GetSingle());
            Assert.AreEqual(0.9f, root.GetProperty("result").GetProperty("Accuracy").GetSingle());
            Assert.AreEqual(4, root.GetProperty("predictionSummary").GetProperty("total").GetInt32());
            Assert.AreEqual(3, root.GetProperty("predictionSummary").GetProperty("correct").GetInt32());
            Assert.AreEqual(1, root.GetProperty("predictionSummary").GetProperty("wrong").GetInt32());
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [TestMethod]
    public void SaveExport_RequiresResult()
    {
        var vm = new ResultsViewModel();

        Assert.ThrowsException<InvalidOperationException>(() => vm.SaveExport("unused.json", []));
    }

    private static UiRunConfig CreateUiConfig() => new()
    {
        Dataset = "Spiral",
        SpiralClasses = 3,
        SpiralSamples = 1000,
        BatchSize = 128,
        Epochs = 100,
        LearningRate = 0.01f,
        ValidationSplit = 0.2f,
        Layers = [new LayerRow("Dense", 2, 3, "Identity", "He")]
    };

    private static RunResult CreateResult() => new(
        ValidationLoss: 0.1f,
        Accuracy: 0.9f,
        Summary: "summary",
        Predictions: [],
        EarlyStopped: false,
        CompletedEpochs: 1,
        Snapshots: null);

    private static List<ScatterPoint> CreatePredictions() =>
    [
        new ScatterPoint(0, 0, Label: 0, Predicted: 0),
        new ScatterPoint(0, 0, Label: 0, Predicted: 1),
        new ScatterPoint(0, 0, Label: 1, Predicted: 1),
        new ScatterPoint(0, 0, Label: 1, Predicted: 1)
    ];
}
