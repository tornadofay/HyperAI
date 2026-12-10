using HyperAI_WPF.Models;
using HyperAI_WPF.ViewModels;
using Microsoft.Extensions.Logging;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class TrainingViewModelTests
{
    [TestMethod]
    public void RunState_TransitionsControlRunStopButtons()
    {
        var vm = new TrainingViewModel();

        Assert.AreEqual(RunState.Idle, vm.State);
        Assert.IsTrue(vm.CanRun);
        Assert.IsFalse(vm.CanStop);

        vm.SetState(RunState.Running, "Running...");
        Assert.IsFalse(vm.CanRun);
        Assert.IsTrue(vm.CanStop);
        Assert.IsTrue(vm.IsRunning);

        vm.SetState(RunState.Cancelling, "Cancelling...");
        Assert.IsFalse(vm.CanRun);
        Assert.IsFalse(vm.CanStop);
        Assert.IsTrue(vm.IsCancelling);

        vm.SetState(RunState.Completed);
        Assert.IsTrue(vm.CanRun);
        Assert.IsFalse(vm.CanStop);
    }

    [TestMethod]
    public void StateChanged_EmitsStateAndStatus()
    {
        var vm = new TrainingViewModel();
        var events = new List<(RunState State, string? Status)>();
        vm.StateChanged += (state, status) => events.Add((state, status));

        vm.SetState(RunState.Running, "Running...");
        vm.SetState(RunState.Completed);

        Assert.AreEqual(2, events.Count);
        Assert.AreEqual((RunState.Running, "Running..."), events[0]);
        Assert.AreEqual((RunState.Completed, "Completed"), events[1]);
    }

    [TestMethod]
    public void Validate_UsesRunConfigValidator()
    {
        var vm = new TrainingViewModel();

        var issues = vm.Validate(new UiRunConfig { Layers = [] });

        Assert.AreEqual(1, issues.Count);
        Assert.AreEqual("Add at least one layer.", issues[0]);
    }

    [TestMethod]
    public void Stop_WhenNotRunning_DoesNothing()
    {
        var vm = new TrainingViewModel();

        vm.Stop();

        Assert.AreEqual(RunState.Idle, vm.State);
        Assert.IsFalse(vm.CancellationToken.IsCancellationRequested);
    }

    [TestMethod]
    public void StartRun_CreatesCancellationTokenAndStopCancelsIt()
    {
        var vm = new TrainingViewModel();

        vm.StartRun();
        var token = vm.CancellationToken;
        Assert.IsTrue(vm.IsRunning);
        Assert.IsFalse(token.IsCancellationRequested);

        vm.Stop();

        Assert.AreEqual(RunState.Cancelling, vm.State);
        Assert.IsTrue(token.IsCancellationRequested);
        Assert.IsFalse(vm.CanStop);
    }

    [TestMethod]
    public void EndRun_DisposesCancellationAndClearsItWithoutChangingState()
    {
        var vm = new TrainingViewModel();
        vm.StartRun();
        vm.SetState(RunState.Completed);

        vm.EndRun();

        Assert.AreEqual(RunState.Completed, vm.State);
        Assert.IsFalse(vm.CancellationToken.IsCancellationRequested);
    }

    [TestMethod]
    public void CancelAndDispose_CancelsDisposesAndClearsCancellationToken()
    {
        var vm = new TrainingViewModel();
        vm.StartRun();
        var token = vm.CancellationToken;

        vm.CancelAndDispose();

        Assert.IsTrue(token.IsCancellationRequested);
        Assert.IsFalse(vm.CancellationToken.IsCancellationRequested);
    }

    [TestMethod]
    public async Task RunTrainingAsync_UsesInjectedRunnerAndPassesCancellationToken()
    {
        var vm = new TrainingViewModel();
        var result = CreateResult();
        var observedToken = CancellationToken.None;
        var completion = new TaskCompletionSource<RunResult>();
        var sink = new HyperAI_WPF.Logging.UiLogSink();
        var progress = new Progress<ProgressInfo>();
        var ui = CreateUiConfig();

        var run = vm.RunTrainingAsync(ui, sink, progress, LogLevel.Information, token =>
        {
            observedToken = token;
            return completion.Task;
        });

        Assert.IsTrue(vm.IsRunning);
        Assert.IsFalse(observedToken.IsCancellationRequested);

        vm.Stop();

        Assert.IsTrue(observedToken.IsCancellationRequested);

        completion.SetResult(result);
        var actual = await run;
        Assert.AreSame(result, actual);
    }

    [TestMethod]
    public void BuildCompletedReport_PreservesOriginalCompletedFormattingAndHistory()
    {
        var ui = CreateUiConfig();
        var result = CreateResult() with
        {
            ValidationLoss = 0.4f,
            Accuracy = 0.75f,
            EarlyStopped = false,
            CompletedEpochs = 10,
            Predictions =
            [
                new ScatterPoint(0, 0, Label: 0, Predicted: 0),
                new ScatterPoint(0, 0, Label: 0, Predicted: 1),
                new ScatterPoint(0, 0, Label: 1, Predicted: 1),
                new ScatterPoint(0, 0, Label: 1, Predicted: 1)
            ],
            Summary = "Network summary"
        };

        var report = TrainingViewModel.BuildCompletedReport(
            ui,
            result,
            lastTrainLoss: 0.3f,
            lastValLoss: 0.35f,
            bestValLoss: 0.25f,
            bestValEpoch: 4);

        StringAssert.Contains(report.ResultText, "Training Completed");
        StringAssert.Contains(report.ResultText, "Final Validation Loss: 0.400000");
        StringAssert.Contains(report.ResultText, "Final Accuracy: 75.00%");
        StringAssert.Contains(report.ResultText, "Correct: 3 | Wrong: 1");
        StringAssert.Contains(report.ResultText, "Confusion matrix (rows=actual, cols=predicted):");
        StringAssert.Contains(report.ResultText, "Suggestions:");
        StringAssert.Contains(report.ResultText, "Network summary");
        Assert.AreEqual(
            "Run summary: Completed | Best val loss: 0.250000 (epoch 4) | Last train: 0.300000 | Last val: 0.350000 | Accuracy: 75.00%",
            report.RunSummary);
        Assert.AreEqual("Completed. Loss=0.400000, Accuracy=75.00%", report.ValidationMessage);
        Assert.AreEqual("Done. Loss=0.400000, Accuracy=75.00%", report.StatusMessage);
        Assert.AreEqual("Completed", report.HistoryStatus);
        Assert.AreEqual(0.4f, report.HistoryValLoss);
        Assert.AreEqual(0.75f, report.HistoryAccuracy);
        Assert.AreEqual("Correct 3/4", report.HistoryNote);
    }

    [TestMethod]
    public void BuildCompletedReport_EarlyStopped_PreservesOriginalTexts()
    {
        var ui = CreateUiConfig();
        var result = CreateResult() with { EarlyStopped = true, CompletedEpochs = 8, ValidationLoss = 0.2f, Accuracy = 0.9f };

        var report = TrainingViewModel.BuildCompletedReport(ui, result, lastTrainLoss: 0.1f, lastValLoss: 0.2f, bestValLoss: 0.15f, bestValEpoch: 3);

        StringAssert.Contains(report.ResultText, "Training Completed (early stopped at epoch 8)");
        StringAssert.Contains(report.RunSummary, "Run summary: Completed (early stopped at epoch 8)");
        Assert.AreEqual("Early stopped at epoch 8. Loss=0.200000, Accuracy=90.00%", report.ValidationMessage);
        Assert.AreEqual("Early stopped @ epoch 8. Loss=0.200000, Accuracy=90.00%", report.StatusMessage);
        Assert.AreEqual("Early Stop", report.HistoryStatus);
        Assert.AreEqual("Stopped @ 8, correct 0/0", report.HistoryNote);
    }

    [TestMethod]
    public void BuildCompletedReport_NoPriorValidation_UsesNaStyle()
    {
        var report = TrainingViewModel.BuildCompletedReport(CreateUiConfig(), CreateResult(), lastTrainLoss: 0, lastValLoss: 0, bestValLoss: 0, bestValEpoch: 0);

        StringAssert.Contains(report.RunSummary, "Best val loss: n/a");
        StringAssert.Contains(report.RunSummary, "Last val: n/a");
    }

    [TestMethod]
    public void BuildCancelledReport_PreservesOriginalTextsAndHistoryValues()
    {
        var report = TrainingViewModel.BuildCancelledReport(lastTrainLoss: 0.1f, lastValLoss: 0.2f, bestValLoss: 0.15f, bestValEpoch: 3);

        Assert.AreEqual("Training cancelled.", report.ResultText);
        Assert.AreEqual(
            "Run summary: Cancelled | Best val loss: 0.150000 (epoch 3) | Last train: 0.100000 | Last val: 0.200000",
            report.RunSummary);
        Assert.AreEqual("Training cancelled.", report.ValidationMessage);
        Assert.AreEqual("Cancelled.", report.StatusMessage);
        Assert.AreEqual("Cancelled", report.HistoryStatus);
        Assert.AreEqual(0.2f, report.HistoryValLoss);
        Assert.IsTrue(float.IsNaN(report.HistoryAccuracy));
        Assert.AreEqual("Cancelled by user", report.HistoryNote);
    }

    [TestMethod]
    public void BuildFailedReport_PreservesOriginalTextsAndHistoryValues()
    {
        var ex = new InvalidOperationException("boom");

        var report = TrainingViewModel.BuildFailedReport(ex);

        StringAssert.Contains(report.ResultText, "InvalidOperationException");
        StringAssert.Contains(report.ResultText, "boom");
        Assert.AreEqual("Run summary: Failed | boom", report.RunSummary);
        Assert.AreEqual("Error: boom", report.ValidationMessage);
        Assert.AreEqual("Error.", report.StatusMessage);
        Assert.AreEqual("Failed", report.HistoryStatus);
        Assert.IsTrue(float.IsNaN(report.HistoryValLoss));
        Assert.IsTrue(float.IsNaN(report.HistoryAccuracy));
        Assert.AreEqual("boom", report.HistoryNote);
    }

    [TestMethod]
    public void CreateHistoryRow_FormatsOriginalHistoryFields()
    {
        var ui = CreateUiConfig();
        ui.Dataset = "Spiral";
        ui.Epochs = 123;
        ui.BatchSize = 64;
        ui.LearningRate = 0.01f;

        var row = TrainingViewModel.CreateHistoryRow(
            ui,
            "Completed",
            valLoss: 0.123456f,
            accuracy: 0.987f,
            note: "note",
            timestamp: new DateTime(2024, 1, 2, 12, 34, 56));

        Assert.AreEqual("12:34:56", row.Time);
        Assert.AreEqual("Spiral", row.Dataset);
        Assert.AreEqual("Completed", row.Status);
        Assert.AreEqual("0.123456", row.ValLoss);
        Assert.AreEqual("98.70%", row.Accuracy);
        Assert.AreEqual(123, row.Epochs);
        Assert.AreEqual(64, row.BatchSize);
        Assert.AreEqual("0.01", row.LearningRate);
        Assert.AreEqual("note", row.Note);
    }

    [TestMethod]
    public void CreateHistoryRow_NaNValuesAndMissingTimestamp_AreHandled()
    {
        var before = DateTime.Now.ToString("HH:mm:ss");

        var row = TrainingViewModel.CreateHistoryRow(CreateUiConfig(), "Cancelled", float.NaN, float.NaN, "x");

        var after = DateTime.Now.ToString("HH:mm:ss");
        Assert.AreEqual("-", row.ValLoss);
        Assert.AreEqual("-", row.Accuracy);
        Assert.IsTrue(row.Time == before || row.Time == after || !string.IsNullOrWhiteSpace(row.Time));
    }

    private static UiRunConfig CreateUiConfig() => new()
    {
        Dataset = "Spiral",
        Epochs = 100,
        BatchSize = 128,
        LearningRate = 0.01f,
        Optimizer = "Adam",
        Loss = "CategoricalCrossEntropy",
        Layers = [new LayerRow("Dense", 2, 2, "Relu", "He")]
    };

    private static RunResult CreateResult() => new(
        ValidationLoss: 0.1f,
        Accuracy: 0.9f,
        Summary: "summary",
        Predictions: [],
        EarlyStopped: false,
        CompletedEpochs: 1,
        Snapshots: null);
}
