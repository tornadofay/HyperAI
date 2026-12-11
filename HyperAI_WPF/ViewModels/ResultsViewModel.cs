using System.ComponentModel;
using System.IO;
using System.Text.Json;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.ViewModels;

public sealed class ResultsViewModel : INotifyPropertyChanged
{
    public RunResult? LastResult { get; private set; }
    public UiRunConfig? LastRunConfig { get; private set; }
    public bool CanExport => LastResult != null;

    private string _resultText = "";
    public string ResultText
    {
        get => _resultText;
        set
        {
            if (_resultText == value) return;
            _resultText = value;
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(ResultText)));
        }
    }

    public event PropertyChangedEventHandler? PropertyChanged;

    public void StartRun(UiRunConfig config)
    {
        LastRunConfig = config;
        LastResult = null;
        ResultText = "";
    }

    public void SetResult(UiRunConfig config, RunResult result)
    {
        LastRunConfig = config;
        LastResult = result;
    }

    public void Clear()
    {
        LastResult = null;
        LastRunConfig = null;
        ResultText = "";
    }

    public RunExportPayload BuildExportPayload(IEnumerable<ScatterPoint> predictions, DateTime? exportedAt = null)
    {
        if (LastResult == null) throw new InvalidOperationException("No completed training result to export yet.");
        return BuildExportPayload(LastRunConfig, LastResult, predictions, exportedAt);
    }

    public void SaveExport(string path, IEnumerable<ScatterPoint> predictions, DateTime? exportedAt = null)
    {
        var payload = BuildExportPayload(predictions, exportedAt);
        var json = SerializeExport(payload);
        File.WriteAllText(path, json);
    }

    public static RunExportPayload BuildExportPayload(
        UiRunConfig? config,
        RunResult result,
        IEnumerable<ScatterPoint> predictions,
        DateTime? exportedAt = null)
    {
        var predictionList = predictions.ToList();
        var (correct, wrong) = RunReportBuilder.CountPredictionCorrectness(predictionList);

        return new RunExportPayload
        {
            exportedAt = (exportedAt ?? DateTime.Now).ToString("o"),
            config = config,
            result = new RunExportResult
            {
                ValidationLoss = result.ValidationLoss,
                Accuracy = result.Accuracy,
                Summary = result.Summary
            },
            predictionSummary = new RunExportPredictionSummary
            {
                total = predictionList.Count,
                correct = correct,
                wrong = wrong,
                confusionMatrix = RunReportBuilder.BuildConfusionMatrix(predictionList)
            }
        };
    }

    public static string SerializeExport(RunExportPayload payload)
        => JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true });
}

public sealed record RunExportPayload
{
    public string exportedAt { get; init; } = "";
    public UiRunConfig? config { get; init; }
    public RunExportResult result { get; init; } = new();
    public RunExportPredictionSummary predictionSummary { get; init; } = new();
}

public sealed record RunExportResult
{
    public float ValidationLoss { get; init; }
    public float Accuracy { get; init; }
    public string Summary { get; init; } = "";
}

public sealed record RunExportPredictionSummary
{
    public int total { get; init; }
    public int correct { get; init; }
    public int wrong { get; init; }
    public string confusionMatrix { get; init; } = "";
}
