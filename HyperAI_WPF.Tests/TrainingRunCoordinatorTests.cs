using System.IO;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class TrainingRunCoordinatorTests
{
    [TestMethod]
    public async Task Run_NoLayers_ShowsWarningAndDoesNotRun()
    {
        var h = CreateHarness();

        await h.Coordinator.RunAsync();

        Assert.AreEqual(1, h.Dialogs.Warnings.Count);
        Assert.AreEqual(0, h.TrainCalls);
        Assert.AreEqual(RunState.Idle, h.Training.State);
        Assert.AreEqual(0, h.Ui.ShowLogsWithWarningsCount);
    }

    [TestMethod]
    public async Task Run_InvalidConfig_ShowsLogsAndSkipsTraining()
    {
        var h = CreateHarness();
        h.Network.Add(new LayerRow("Dense", 2, 3, "Relu", "He"));
        h.Config = new UiRunConfig { Layers = [] };

        await h.Coordinator.RunAsync();

        Assert.AreEqual(1, h.Ui.ShowLogsWithWarningsCount);
        Assert.AreEqual(0, h.TrainCalls);
        Assert.AreEqual(RunState.Idle, h.Training.State);
        StringAssert.Contains(h.Main.ConfigValidationText, "Add at least one layer.");
        Assert.AreEqual("#FF8C00", h.Main.ConfigValidationForeground);
        Assert.AreEqual("Fix configuration before training.", h.Main.StatusText);
    }

    [TestMethod]
    public async Task Run_Completed_AppliesResultSummaryHistoryAndState()
    {
        var result = CreateResult();
        var h = CreateHarness(train: _ => Task.FromResult(result));
        h.Network.Add(new LayerRow("Dense", 2, 3, "Relu", "He"));

        await h.Coordinator.RunAsync();

        Assert.AreSame(result, h.Results.LastResult);
        StringAssert.Contains(h.Results.ResultText, "Training Completed");
        StringAssert.StartsWith(h.Main.RunSummaryText, "Run summary: Completed");
        Assert.AreEqual("#228B22", h.Main.ConfigValidationForeground);
        Assert.AreEqual(RunState.Completed, h.Training.State);
        Assert.AreEqual(1, h.History.History.Count);
        Assert.AreEqual("Completed", h.History.History[0].Status);
        Assert.IsNotNull(h.History.History[0].Config, "History should record the full run config.");
        Assert.AreEqual("Spiral", h.History.History[0].Config!.Dataset);
        Assert.IsFalse(string.IsNullOrWhiteSpace(h.Config.SaveNetworkFile), "A weight file path should be assigned to every run.");
        StringAssert.EndsWith(h.Config.SaveNetworkFile!, ".json");
        Assert.AreEqual(h.Config.SaveNetworkFile, h.Coordinator.LastSavedNetworkFile,
            "Completed runs expose their saved weights for Continue Training.");
        Assert.AreEqual(1, h.Ui.RenderPredictionPointsCount);
        Assert.AreEqual(1, h.Ui.ClearPredictionChartCount);
        Assert.AreEqual(1, h.Ui.RefreshLogsCount);
        Assert.AreEqual(1, h.TrainCalls);
    }

    [TestMethod]
    public async Task Run_WithInitialNetworkFile_PassesPathToRunner()
    {
        var h = CreateHarness(train: _ => Task.FromResult(CreateResult()));
        h.Network.Add(new LayerRow("Dense", 2, 3, "Relu", "He"));

        await h.Coordinator.RunAsync(@"C:\models\before.json");

        Assert.AreEqual(@"C:\models\before.json", h.Config.InitialNetworkFile);
    }

    [TestMethod]
    public async Task Run_Cancelled_MapsToCancelledStateAndHistory()
    {
        var h = CreateHarness(train: _ => Task.FromException<RunResult>(new OperationCanceledException()));
        h.Network.Add(new LayerRow("Dense", 2, 3, "Relu", "He"));

        await h.Coordinator.RunAsync();

        Assert.AreEqual(RunState.Cancelled, h.Training.State);
        Assert.AreEqual("#FF8C00", h.Main.ConfigValidationForeground);
        StringAssert.StartsWith(h.Main.RunSummaryText, "Run summary: Cancelled");
        Assert.AreEqual("Training cancelled.", h.Results.ResultText);
        Assert.AreEqual(1, h.History.History.Count);
        Assert.AreEqual("Cancelled", h.History.History[0].Status);
        Assert.AreEqual(0, h.Ui.ShowLogsWithWarningsCount);
        Assert.IsNull(h.Coordinator.LastSavedNetworkFile, "Cancelled runs save no weights to continue from.");
    }

    [TestMethod]
    public async Task Run_Failed_ShowsLogsAndMapsToFailedState()
    {
        var h = CreateHarness(train: _ => Task.FromException<RunResult>(new InvalidOperationException("boom")));
        h.Network.Add(new LayerRow("Dense", 2, 3, "Relu", "He"));

        await h.Coordinator.RunAsync();

        Assert.AreEqual(RunState.Failed, h.Training.State);
        Assert.AreEqual("#B22222", h.Main.ConfigValidationForeground);
        Assert.AreEqual(1, h.Ui.ShowLogsWithWarningsCount);
        StringAssert.Contains(h.Main.ConfigValidationText, "boom");
        StringAssert.Contains(h.Results.ResultText, "boom");
        Assert.AreEqual(1, h.History.History.Count);
        Assert.AreEqual("Failed", h.History.History[0].Status);
    }

    [TestMethod]
    public void ReportProgress_UpdatesViewModelsOnly()
    {
        var h = CreateHarness();
        var snapshot = new PredictionSnapshot(1, [new ScatterPoint(0, 0, Label: 0, Predicted: 1)]);

        h.Coordinator.ReportProgress(new ProgressInfo(
            Epoch: 1,
            TotalEpochs: 10,
            Batch: -1,
            TotalBatches: 5,
            Loss: 0.5f,
            TrainLoss: 0.6f,
            HasValidation: true,
            Snapshot: snapshot));

        Assert.AreEqual(10, h.Progress.EpochMaximum);
        Assert.AreEqual(1, h.Progress.EpochValue);
        Assert.AreEqual(5, h.Progress.BatchMaximum);
        Assert.AreEqual(0, h.Progress.BatchValue);
        Assert.AreEqual("Epoch 1/10 Batch 0/5 Loss=0.500000", h.Main.StatusText);
        StringAssert.StartsWith(h.Main.RunSummaryText, "Run summary: Epoch 1/10");
        Assert.AreEqual(1, h.Progress.ValidationLossPoints.Count);
        Assert.AreEqual(0.5f, h.Progress.LastValLoss);
        Assert.IsTrue(h.Progress.ProgressText.Length > 0);
        Assert.AreEqual(0, h.Progress.SnapshotMaximum);
        Assert.AreEqual(0, h.Progress.SnapshotIndex);
        Assert.AreEqual("1/1", h.Progress.SnapshotInfo);
        Assert.AreEqual(1, h.Ui.DrawChartCount);
    }

    private static TrainingRunHarness CreateHarness(
        Func<CancellationToken, Task<RunResult>>? train = null)
    {
        var main = new MainWindowViewModel(
            () => Task.CompletedTask,
            () => Task.CompletedTask,
            () => { },
            () => { },
            () => { },
            () => { },
            () => { },
            () => { },
            () => { });

        var training = new TrainingViewModel();
        var progress = new ProgressViewModel();
        var results = new ResultsViewModel();
        var history = new HistoryViewModel(Path.Combine(
            Path.GetTempPath(), "opencode", Guid.NewGuid().ToString("N"), "run-history.json"));
        var logs = new LogsViewModel { MinLogLevel = "Information" };
        var network = new NetworkViewModel();
        var dialogs = new FakeDialogService();
        var ui = new FakeTrainingRunUi();

        var harness = new TrainingRunHarness(main, training, progress, results, history, logs, network, dialogs, ui);
        Func<CancellationToken, Task<RunResult>>? countedTrain = train is null
            ? null
            : cancellationToken =>
            {
                harness.IncrementTrainCalls();
                return train(cancellationToken);
            };

        harness.Coordinator = new TrainingRunCoordinator(
            main,
            training,
            progress,
            results,
            history,
            logs,
            network,
            dialogs,
            ui,
            () => harness.Config,
            countedTrain);
        return harness;
    }

    private static UiRunConfig CreateValidConfig() => new()
    {
        Dataset = "Spiral",
        SpiralClasses = 3,
        Layers = [new LayerRow("Dense", 2, 3, "Relu", "He")]
    };

    private static RunResult CreateResult() => new(
        ValidationLoss: 0.25f,
        Accuracy: 0.9f,
        Summary: "summary",
        Predictions:
        [
            new ScatterPoint(0, 0, Label: 0, Predicted: 0),
            new ScatterPoint(1, 1, Label: 1, Predicted: 1)
        ],
        EarlyStopped: false,
        CompletedEpochs: 3);

    private sealed class TrainingRunHarness
    {
        public TrainingRunHarness(
            MainWindowViewModel main,
            TrainingViewModel training,
            ProgressViewModel progress,
            ResultsViewModel results,
            HistoryViewModel history,
            LogsViewModel logs,
            NetworkViewModel network,
            FakeDialogService dialogs,
            FakeTrainingRunUi ui)
        {
            Main = main;
            Training = training;
            Progress = progress;
            Results = results;
            History = history;
            Logs = logs;
            Network = network;
            Dialogs = dialogs;
            Ui = ui;
            Config = CreateValidConfig();
        }

        public MainWindowViewModel Main { get; }
        public TrainingViewModel Training { get; }
        public ProgressViewModel Progress { get; }
        public ResultsViewModel Results { get; }
        public HistoryViewModel History { get; }
        public LogsViewModel Logs { get; }
        public NetworkViewModel Network { get; }
        public FakeDialogService Dialogs { get; }
        public FakeTrainingRunUi Ui { get; }
        public UiRunConfig Config { get; set; }
        public int TrainCalls { get; private set; }
        public TrainingRunCoordinator Coordinator { get; set; } = null!;

        public void IncrementTrainCalls() => TrainCalls++;
    }

    private sealed class FakeTrainingRunUi : ITrainingRunUi
    {
        public int ShowLogsWithWarningsCount { get; private set; }
        public int RefreshLogsCount { get; private set; }
        public int ClearPredictionChartCount { get; private set; }
        public int DrawChartCount { get; private set; }
        public int RenderPredictionPointsCount { get; private set; }

        public void ShowLogsWithWarnings() => ShowLogsWithWarningsCount++;
        public void RefreshLogs() => RefreshLogsCount++;
        public void ClearPredictionChart() => ClearPredictionChartCount++;
        public void DrawChart() => DrawChartCount++;
        public void RenderPredictionPoints() => RenderPredictionPointsCount++;
    }

    private sealed class FakeDialogService : IDialogService
    {
        public List<string> Warnings { get; } = [];
        public List<string> Errors { get; } = [];
        public List<string> Infos { get; } = [];

        public string? OpenFile(string filter, string? title = null) => null;
        public string? SaveFile(string filter, string? fileName = null, string? title = null) => null;
        public void ShowInfo(string message, string title) => Infos.Add(message);
        public void ShowWarning(string message, string title) => Warnings.Add(message);
        public void ShowError(string message, string title) => Errors.Add(message);
        public LayerRow? EditLayer(LayerRow template, int suggestedSize, string title) => null;
    }
}
