using HyperAI_WPF.Models;
using HyperAI_WPF.ViewModels;
using Microsoft.Extensions.Logging;

namespace HyperAI_WPF.Services;

/// <summary>
/// The view-level actions a training run needs. Everything else is driven through view models.
/// </summary>
public interface ITrainingRunUi
{
    /// <summary>Select the log tab and show warning/error entries.</summary>
    void ShowLogsWithWarnings();

    /// <summary>Re-render the log list after the view model is cleared.</summary>
    void RefreshLogs();

    /// <summary>Clear the prediction chart (no view-model state involved).</summary>
    void ClearPredictionChart();

    void DrawChart();
    void RenderPredictionPoints();
}

/// <summary>
/// Owns the training run lifecycle: validation, progress reporting, result/report application,
/// history, and the log/results UI state. Views are only touched through <see cref="ITrainingRunUi"/>.
/// </summary>
public sealed class TrainingRunCoordinator
{
    private const string WarningColor = "#FF8C00";
    private const string NeutralColor = "#696969";
    private const string SuccessColor = "#228B22";
    private const string ErrorColor = "#B22222";

    private readonly MainWindowViewModel _main;
    private readonly TrainingViewModel _training;
    private readonly ProgressViewModel _progress;
    private readonly ResultsViewModel _results;
    private readonly HistoryViewModel _history;
    private readonly LogsViewModel _logs;
    private readonly NetworkViewModel _network;
    private readonly IDialogService _dialogs;
    private readonly ITrainingRunUi _ui;
    private readonly Func<UiRunConfig> _captureConfig;
    private readonly Func<CancellationToken, Task<RunResult>>? _train;

    /// <summary>Absolute path of the weights saved by the most recent completed run, if any.</summary>
    public string? LastSavedNetworkFile { get; private set; }

    public TrainingRunCoordinator(
        MainWindowViewModel main,
        TrainingViewModel training,
        ProgressViewModel progress,
        ResultsViewModel results,
        HistoryViewModel history,
        LogsViewModel logs,
        NetworkViewModel network,
        IDialogService dialogs,
        ITrainingRunUi ui,
        Func<UiRunConfig> captureConfig,
        Func<CancellationToken, Task<RunResult>>? train = null)
    {
        _main = main;
        _training = training;
        _progress = progress;
        _results = results;
        _history = history;
        _logs = logs;
        _network = network;
        _dialogs = dialogs;
        _ui = ui;
        _captureConfig = captureConfig;
        _train = train;
    }

    public async Task RunAsync(string? initialNetworkFile = null)
    {
        if (_network.Layers.Count == 0)
        {
            _dialogs.ShowWarning("Add at least one layer.", "Network");
            return;
        }

        var ui = _captureConfig();
        ui.InitialNetworkFile = initialNetworkFile;
        ui.SaveNetworkFile = TrainedNetworkStore.CreateNewPath(_history.HistoryDirectory);
        var issues = _training.Validate(ui);
        if (issues.Count > 0)
        {
            _ui.ShowLogsWithWarnings();
            _main.ConfigValidationText = "Config issues: " + string.Join(" | ", issues);
            _main.ConfigValidationForeground = WarningColor;
            _main.StatusText = "Fix configuration before training.";
            return;
        }

        _main.ConfigValidationText = "Configuration OK. Starting...";
        _main.ConfigValidationForeground = NeutralColor;

        _logs.ClearLogs();
        _progress.ClearProgressLines();
        _progress.ClearChartData();
        _progress.ResetRunMetrics();
        _ui.RefreshLogs();
        _ui.ClearPredictionChart();
        _results.StartRun(ui);
        _main.RaiseCommandStatesChanged();
        _main.RunSummaryText = "Run summary: running...";

        try
        {
            var progress = new Progress<ProgressInfo>(ReportProgress);
            var minLogLevel = Enum.TryParse<LogLevel>(_logs.MinLogLevel, out var level) ? level : LogLevel.Information;
            var result = await _training.RunTrainingAsync(ui, _logs.Sink, progress, minLogLevel, _train);

            _results.SetResult(ui, result);
            _main.RaiseCommandStatesChanged();
            _progress.SetLastPredictionDetails(result.Predictions);
            _ui.RenderPredictionPoints();

            var report = TrainingViewModel.BuildCompletedReport(
                ui,
                result,
                _progress.LastTrainLoss,
                _progress.LastValLoss,
                _progress.BestValLoss,
                _progress.BestValEpoch);

            ApplyReport(ui, report);
            _main.ConfigValidationForeground = SuccessColor;
            _training.SetState(RunState.Completed, report.StatusMessage);
        }
        catch (OperationCanceledException)
        {
            var report = TrainingViewModel.BuildCancelledReport(
                _progress.LastTrainLoss,
                _progress.LastValLoss,
                _progress.BestValLoss,
                _progress.BestValEpoch);

            ApplyReport(ui, report);
            _main.ConfigValidationForeground = WarningColor;
            _training.SetState(RunState.Cancelled, report.StatusMessage);
        }
        catch (Exception ex)
        {
            var report = TrainingViewModel.BuildFailedReport(ex);

            _ui.ShowLogsWithWarnings();
            ApplyReport(ui, report);
            _main.ConfigValidationForeground = ErrorColor;
            _training.SetState(RunState.Failed, report.StatusMessage);
        }
        finally
        {
            _training.EndRun();
            _main.RaiseCommandStatesChanged();
        }
    }

    /// <summary>
    /// Applies a progress update to the view models only. Progress bars, snapshot slider, snapshot
    /// text, run summary, and status are bound, so writing the controls directly would clear bindings.
    /// </summary>
    public void ReportProgress(ProgressInfo progressInfo)
    {
        var update = _progress.ApplyProgress(progressInfo);

        _main.StatusText = update.StatusText;

        if (update.IsEpochCompleted)
        {
            if (update.RenderedProgressLines != null)
                _progress.UpdateRenderedProgress(update.RenderedProgressLines);

            if (update.SnapshotAdded)
                _progress.SetSnapshotState(
                    update.SnapshotCount - 1,
                    update.SnapshotIndex,
                    $"{update.SnapshotCount}/{update.SnapshotCount}");

            if (update.RunSummary != null)
                _main.RunSummaryText = update.RunSummary;
        }

        if (update.ShouldDraw) _ui.DrawChart();
    }

    private void ApplyReport(UiRunConfig ui, TrainingRunReport report)
    {
        _results.ResultText = report.ResultText;
        _main.RunSummaryText = report.RunSummary;
        var row = TrainingViewModel.CreateHistoryRow(ui, report.HistoryStatus, report.HistoryValLoss, report.HistoryAccuracy, report.HistoryNote);
        row.Config = ui;
        row.NetworkFile = TrainedNetworkStore.ToStoredPath(_history.HistoryDirectory, ui.SaveNetworkFile);
        _history.AddHistoryRow(row);
        _main.ConfigValidationText = report.ValidationMessage;

        // Only completed/early-stopped runs save weights; cancelled or failed runs have nothing to continue from.
        if (report.HistoryStatus is "Completed" or "Early Stop" && !string.IsNullOrWhiteSpace(ui.SaveNetworkFile))
            LastSavedNetworkFile = ui.SaveNetworkFile;
    }
}
