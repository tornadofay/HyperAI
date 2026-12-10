using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class RunReportBuilderTests
{
    [TestMethod]
    public void CountPredictionCorrectness_ReturnsCorrectAndWrongCounts()
    {
        var points = new List<ScatterPoint>
        {
            new(0, 0, Label: 0, Predicted: 0),
            new(0, 0, Label: 0, Predicted: 1),
            new(0, 0, Label: 1, Predicted: 1),
            new(0, 0, Label: 1, Predicted: 1)
        };

        var result = RunReportBuilder.CountPredictionCorrectness(points);

        Assert.AreEqual(3, result.correct);
        Assert.AreEqual(1, result.wrong);
    }

    [TestMethod]
    public void BuildConfusionMatrix_EmptyPoints_ReturnsNoPredictionData()
    {
        Assert.AreEqual("No prediction data.", RunReportBuilder.BuildConfusionMatrix([]));
    }

    [TestMethod]
    public void BuildConfusionMatrix_RowsAreActualColumnsArePredicted()
    {
        var points = new List<ScatterPoint>
        {
            new(0, 0, Label: 0, Predicted: 0),
            new(0, 0, Label: 0, Predicted: 1),
            new(0, 0, Label: 0, Predicted: 1),
            new(0, 0, Label: 1, Predicted: 0),
            new(0, 0, Label: 1, Predicted: 1)
        };

        var output = RunReportBuilder.BuildConfusionMatrix(points);
        var lines = output.Split(Environment.NewLine);

        var header = "actual\\pred".PadRight(14) + "P0".PadLeft(8) + "P1".PadLeft(8);
        var a0 = "A0".PadRight(14) + 1.ToString().PadLeft(8) + 2.ToString().PadLeft(8);
        var a1 = "A1".PadRight(14) + 1.ToString().PadLeft(8) + 1.ToString().PadLeft(8);

        Assert.AreEqual("Confusion matrix (rows=actual, cols=predicted):", lines[0]);
        Assert.AreEqual(header, lines[1]);
        Assert.AreEqual(a0, lines[2]);
        Assert.AreEqual(a1, lines[3]);
    }

    [TestMethod]
    public void BuildConfusionMatrix_IgnoresNegativeLabelsAndPredictions()
    {
        var points = new List<ScatterPoint>
        {
            new(0, 0, Label: 0, Predicted: 1),
            new(0, 0, Label: -1, Predicted: 0),
            new(0, 0, Label: 0, Predicted: -1)
        };

        var output = RunReportBuilder.BuildConfusionMatrix(points);

        var lines = output.Split(Environment.NewLine);
        Assert.AreEqual(4, lines.Length); // header + column header + 2 actual rows; size comes from valid max class 1.
    }

    [TestMethod]
    public void BuildSuggestions_ReturnsFallbackWhenNoIssuesDetected()
    {
        var ui = ValidConfig();
        var result = new RunResult(ValidationLoss: 0.05f, Accuracy: 0.95f, Summary: "", Predictions: []);

        var output = RunReportBuilder.BuildSuggestions(ui, result, lastTrainLoss: 0.05f, bestValLoss: 0.05f, bestValEpoch: 1, completedEpochs: 10);

        StringAssert.Contains(output, "Suggestions:");
        StringAssert.Contains(output, "- No obvious issues. Try changing LR, width/depth, or difficulty to compare.");
    }

    [TestMethod]
    public void BuildSuggestions_IncludesRelevantTrainingDiagnostics()
    {
        var ui = ValidConfig();
        ui.Dataset = "Spiral";
        ui.Optimizer = "SGD";
        ui.LearningRate = 0.02f;
        ui.Layers = [new LayerRow("Dense", 2, 32, "Relu", "He")];
        var result = new RunResult(ValidationLoss: 0.4f, Accuracy: 0.5f, Summary: "", Predictions: []);

        var output = RunReportBuilder.BuildSuggestions(ui, result, lastTrainLoss: 0.1f, bestValLoss: 0.4f, bestValEpoch: 1, completedEpochs: 10);

        StringAssert.Contains(output, "High loss / low accuracy");
        StringAssert.Contains(output, "possible overfitting");
        StringAssert.Contains(output, "Learning rate may be high");
        StringAssert.Contains(output, "SGD can be slower");
        StringAssert.Contains(output, "3+ Dense layers");
    }

    [TestMethod]
    public void BuildSuggestions_ReportsEarlyStoppingAndBestEpochGap()
    {
        var ui = ValidConfig();
        var result = new RunResult(ValidationLoss: 0.1f, Accuracy: 0.9f, Summary: "", Predictions: [], EarlyStopped: true, CompletedEpochs: 30);

        var earlyStopped = RunReportBuilder.BuildSuggestions(ui, result, lastTrainLoss: 0.1f, bestValLoss: 0.1f, bestValEpoch: 1, completedEpochs: 30);
        StringAssert.Contains(earlyStopped, "Early stopping triggered at epoch 30");

        var notEarlyStopped = result with { EarlyStopped = false };
        var notStopped = RunReportBuilder.BuildSuggestions(ui, notEarlyStopped, lastTrainLoss: 0.1f, bestValLoss: 0.1f, bestValEpoch: 1, completedEpochs: 30);
        StringAssert.Contains(notStopped, "Validation stopped improving long ago");
    }

    private static UiRunConfig ValidConfig() => new()
    {
        Dataset = "Spiral",
        LearningRate = 0.01f,
        Optimizer = "Adam",
        Layers =
        [
            new LayerRow("Dense", 2, 32, "Relu", "He"),
            new LayerRow("Dense", 32, 32, "Relu", "He"),
            new LayerRow("Dense", 32, 3, "Identity", "He")
        ]
    };
}
