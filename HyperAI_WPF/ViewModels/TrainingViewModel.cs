using System.Globalization;
using HyperAI_WPF.Logging;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;
using Microsoft.Extensions.Logging;

namespace HyperAI_WPF.ViewModels;

public sealed class TrainingViewModel : IDisposable
{
    private CancellationTokenSource? _cts;
    private bool _disposed;

    public RunState State { get; private set; } = RunState.Idle;
    public event Action<RunState, string?>? StateChanged;

    public bool CanRun => State != RunState.Running && State != RunState.Cancelling;
    public bool CanStop => State == RunState.Running;
    public bool IsRunning => State == RunState.Running;
    public bool IsCancelling => State == RunState.Cancelling;
    public CancellationToken CancellationToken => _cts?.Token ?? CancellationToken.None;

    public List<string> Validate(UiRunConfig ui) => RunConfigValidator.Validate(ui);

    public void SetState(RunState state, string? status = null)
    {
        State = state;
        StateChanged?.Invoke(state, status ?? state.ToString());
    }

    public void StartRun()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_cts != null)
        {
            _cts.Cancel();
            _cts.Dispose();
        }

        _cts = new CancellationTokenSource();
        SetState(RunState.Running, "Running...");
    }

    public void Stop()
    {
        if (State != RunState.Running) return;

        SetState(RunState.Cancelling, "Cancelling...");
        _cts?.Cancel();
    }

    public void EndRun()
    {
        _cts?.Dispose();
        _cts = null;
    }

    public void CancelAndDispose()
    {
        if (_cts != null)
        {
            _cts.Cancel();
            _cts.Dispose();
            _cts = null;
        }
    }

    public async Task<RunResult> RunTrainingAsync(
        UiRunConfig ui,
        UiLogSink sink,
        IProgress<ProgressInfo> progress,
        LogLevel minLogLevel,
        Func<CancellationToken, Task<RunResult>>? train = null)
    {
        StartRun();
        var cancellationToken = CancellationToken;

        if (train != null)
            return await train(cancellationToken);

        var runner = new TrainingRunner();
        return await Task.Run(() => runner.RunAsync(ui, sink, progress, cancellationToken, minLogLevel));
    }

    public static TrainingRunReport BuildCompletedReport(
        UiRunConfig ui,
        RunResult result,
        float lastTrainLoss,
        float lastValLoss,
        float bestValLoss,
        int bestValEpoch)
    {
        var (correct, wrong) = RunReportBuilder.CountPredictionCorrectness(result.Predictions);
        var confusion = RunReportBuilder.BuildConfusionMatrix(result.Predictions);
        var suggestions = RunReportBuilder.BuildSuggestions(ui, result, lastTrainLoss, bestValLoss, bestValEpoch, result.CompletedEpochs);
        var statusText = result.EarlyStopped ? $"Completed (early stopped at epoch {result.CompletedEpochs})" : "Completed";

        var resultText = $"Training {statusText}{Environment.NewLine}Final Validation Loss: {result.ValidationLoss:F6}{Environment.NewLine}Final Accuracy: {result.Accuracy:P2}{Environment.NewLine}Correct: {correct} | Wrong: {wrong}{Environment.NewLine}{Environment.NewLine}{confusion}{Environment.NewLine}{Environment.NewLine}{suggestions}{Environment.NewLine}{Environment.NewLine}{result.Summary}";
        var runSummary = $"Run summary: {statusText} | Best val loss: {(bestValEpoch > 0 ? bestValLoss.ToString("F6") : "n/a")} (epoch {bestValEpoch}) | Last train: {lastTrainLoss:F6} | Last val: {(bestValEpoch > 0 ? lastValLoss.ToString("F6") : "n/a")} | Accuracy: {result.Accuracy:P2}";
        var validationMessage = result.EarlyStopped
            ? $"Early stopped at epoch {result.CompletedEpochs}. Loss={result.ValidationLoss:F6}, Accuracy={result.Accuracy:P2}"
            : $"Completed. Loss={result.ValidationLoss:F6}, Accuracy={result.Accuracy:P2}";
        var statusMessage = result.EarlyStopped
            ? $"Early stopped @ epoch {result.CompletedEpochs}. Loss={result.ValidationLoss:F6}, Accuracy={result.Accuracy:P2}"
            : $"Done. Loss={result.ValidationLoss:F6}, Accuracy={result.Accuracy:P2}";
        var historyStatus = result.EarlyStopped ? "Early Stop" : "Completed";
        var historyNote = result.EarlyStopped
            ? $"Stopped @ {result.CompletedEpochs}, correct {correct}/{correct + wrong}"
            : $"Correct {correct}/{correct + wrong}";

        return new TrainingRunReport
        {
            ResultText = resultText,
            RunSummary = runSummary,
            ValidationMessage = validationMessage,
            StatusMessage = statusMessage,
            HistoryStatus = historyStatus,
            HistoryValLoss = result.ValidationLoss,
            HistoryAccuracy = result.Accuracy,
            HistoryNote = historyNote
        };
    }

    public static TrainingRunReport BuildCancelledReport(
        float lastTrainLoss,
        float lastValLoss,
        float bestValLoss,
        int bestValEpoch)
    {
        var runSummary = $"Run summary: Cancelled | Best val loss: {(bestValEpoch > 0 ? bestValLoss.ToString("F6") : "n/a")} (epoch {bestValEpoch}) | Last train: {lastTrainLoss:F6} | Last val: {(bestValEpoch > 0 ? lastValLoss.ToString("F6") : "n/a")}";

        return new TrainingRunReport
        {
            ResultText = "Training cancelled.",
            RunSummary = runSummary,
            ValidationMessage = "Training cancelled.",
            StatusMessage = "Cancelled.",
            HistoryStatus = "Cancelled",
            HistoryValLoss = lastValLoss,
            HistoryAccuracy = float.NaN,
            HistoryNote = "Cancelled by user"
        };
    }

    public static TrainingRunReport BuildFailedReport(Exception ex)
    {
        return new TrainingRunReport
        {
            ResultText = ex.ToString(),
            RunSummary = $"Run summary: Failed | {ex.Message}",
            ValidationMessage = "Error: " + ex.Message,
            StatusMessage = "Error.",
            HistoryStatus = "Failed",
            HistoryValLoss = float.NaN,
            HistoryAccuracy = float.NaN,
            HistoryNote = ex.Message
        };
    }

    public static RunHistoryRow CreateHistoryRow(
        UiRunConfig ui,
        string status,
        float valLoss,
        float accuracy,
        string note,
        DateTime? timestamp = null)
    {
        return new RunHistoryRow
        {
            Time = (timestamp ?? DateTime.Now).ToString("HH:mm:ss"),
            Dataset = ui.Dataset,
            Status = status,
            ValLoss = float.IsNaN(valLoss) ? "-" : valLoss.ToString("F6"),
            Accuracy = float.IsNaN(accuracy) ? "-" : accuracy.ToString("P2"),
            Epochs = ui.Epochs,
            BatchSize = ui.BatchSize,
            LearningRate = ui.LearningRate.ToString(CultureInfo.InvariantCulture),
            Note = note
        };
    }

    public void Dispose()
    {
        if (_disposed) return;
        CancelAndDispose();
        _disposed = true;
    }
}

public sealed record TrainingRunReport
{
    public string ResultText { get; init; } = "";
    public string RunSummary { get; init; } = "";
    public string ValidationMessage { get; init; } = "";
    public string StatusMessage { get; init; } = "";
    public string HistoryStatus { get; init; } = "";
    public float HistoryValLoss { get; init; }
    public float HistoryAccuracy { get; init; }
    public string HistoryNote { get; init; } = "";
}
