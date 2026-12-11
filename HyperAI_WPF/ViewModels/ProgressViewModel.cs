using HyperAI_WPF.Models;

namespace HyperAI_WPF.ViewModels;

using System.ComponentModel;

public sealed class ProgressViewModel : INotifyPropertyChanged
{
    public const int MaxBatchPoints = 2000;
    public const int MaxProgressLines = 1000;
    public const int MaxSnapshotPoints = 2000;
    public const int ChartDrawIntervalMilliseconds = 100;

    public event PropertyChangedEventHandler? PropertyChanged;
    private void Raise(string name) => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));

    private string _progressText = "";
    public string ProgressText { get => _progressText; private set { if (_progressText == value) return; _progressText = value; Raise(nameof(ProgressText)); } }

    private string _snapshotInfo = "0/0";
    public string SnapshotInfo { get => _snapshotInfo; private set { if (_snapshotInfo == value) return; _snapshotInfo = value; Raise(nameof(SnapshotInfo)); } }

    private string _previewInfo = "";
    public string PreviewInfo { get => _previewInfo; set { if (_previewInfo == value) return; _previewInfo = value; Raise(nameof(PreviewInfo)); } }

    private int _snapshotMaximum;
    public int SnapshotMaximum { get => _snapshotMaximum; private set { if (_snapshotMaximum == value) return; _snapshotMaximum = value; Raise(nameof(SnapshotMaximum)); } }

    private int _snapshotIndex;
    public int SnapshotIndex
    {
        get => _snapshotIndex;
        set
        {
            if (_snapshotIndex == value) return;
            _snapshotIndex = value;
            Raise(nameof(SnapshotIndex));
            ApplySnapshotSelection(value);
        }
    }

    private bool _showCorrectness;
    public bool ShowCorrectness
    {
        get => _showCorrectness;
        set
        {
            if (_showCorrectness == value) return;
            _showCorrectness = value;
            Raise(nameof(ShowCorrectness));
        }
    }

    private int _epochMaximum = 1;
    public int EpochMaximum { get => _epochMaximum; private set { if (_epochMaximum == value) return; _epochMaximum = value; Raise(nameof(EpochMaximum)); } }

    private int _epochValue;
    public int EpochValue { get => _epochValue; private set { if (_epochValue == value) return; _epochValue = value; Raise(nameof(EpochValue)); } }

    private int _batchMaximum = 1;
    public int BatchMaximum { get => _batchMaximum; private set { if (_batchMaximum == value) return; _batchMaximum = value; Raise(nameof(BatchMaximum)); } }

    private int _batchValue;
    public int BatchValue { get => _batchValue; private set { if (_batchValue == value) return; _batchValue = value; Raise(nameof(BatchValue)); } }

    public List<(double x, double y)> ValidationLossPoints { get; } = [];
    public List<(double x, double y)> BatchLossPoints { get; } = [];
    public List<(double x, double y, int label)> PredictionPoints { get; } = [];
    public List<ScatterPoint> LastPredictionDetails { get; } = [];
    public List<PredictionSnapshot> PredictionSnapshots { get; } = [];
    public Queue<string> ProgressLines { get; } = new();

    public DateTime LastChartDrawUtc { get; private set; } = DateTime.MinValue;
    public int BatchStep { get; private set; }
    public float BestValLoss { get; private set; } = float.PositiveInfinity;
    public int BestValEpoch { get; private set; }
    public float LastTrainLoss { get; private set; }
    public float LastValLoss { get; private set; }

    public ProgressUpdate ApplyProgress(ProgressInfo p, DateTime? utcNow = null)
    {
        var now = utcNow ?? DateTime.UtcNow;
        int epochMaximum = Math.Max(1, p.TotalEpochs);
        int epochValue = Math.Min(p.Epoch, p.TotalEpochs);
        int batchMaximum = Math.Max(1, p.TotalBatches);
        int batchValue = Math.Min(Math.Max(0, p.Batch), p.TotalBatches);
        string statusText = $"Epoch {p.Epoch}/{p.TotalEpochs} Batch {Math.Max(0, p.Batch)}/{p.TotalBatches} Loss={p.Loss:F6}";

        EpochMaximum = epochMaximum;
        EpochValue = epochValue;
        BatchMaximum = batchMaximum;
        BatchValue = batchValue;

        bool shouldDraw = false;
        string? renderedProgressLines = null;
        string? runSummary = null;
        bool snapshotAdded = false;
        int snapshotIndex = -1;
        int snapshotCount = PredictionSnapshots.Count;

        if (p.Batch < 0)
        {
            renderedProgressLines = AppendProgressLine(BuildEpochProgressLine(p));
            LastTrainLoss = p.TrainLoss;
            if (p.HasValidation)
            {
                ValidationLossPoints.Add((p.Epoch, p.Loss));
                LastValLoss = p.Loss;
                if (p.Loss < BestValLoss)
                {
                    BestValLoss = p.Loss;
                    BestValEpoch = p.Epoch;
                }
            }
            if (p.Snapshot != null)
            {
                PredictionSnapshots.Add(p.Snapshot);
                snapshotAdded = true;
                snapshotIndex = PredictionSnapshots.Count - 1;
                snapshotCount = PredictionSnapshots.Count;
            }
            runSummary = BuildRunSummary(p.TotalEpochs, p.Epoch);
            shouldDraw = true;
        }
        else
        {
            BatchStep++;
            BatchLossPoints.Add((BatchStep, p.Loss));
            if (BatchLossPoints.Count > MaxBatchPoints)
                BatchLossPoints.RemoveRange(0, BatchLossPoints.Count - MaxBatchPoints);

            shouldDraw = (now - LastChartDrawUtc).TotalMilliseconds >= ChartDrawIntervalMilliseconds;
        }

        if (shouldDraw)
            LastChartDrawUtc = now;

        return new ProgressUpdate
        {
            StatusText = statusText,
            ShouldDraw = shouldDraw,
            IsEpochCompleted = p.Batch < 0,
            RenderedProgressLines = renderedProgressLines,
            RunSummary = runSummary,
            SnapshotAdded = snapshotAdded,
            SnapshotIndex = snapshotIndex,
            SnapshotCount = snapshotCount
        };
    }

    public string? AppendProgressLine(string line)
    {
        ProgressLines.Enqueue(line);
        while (ProgressLines.Count > MaxProgressLines)
            ProgressLines.Dequeue();

        if (ProgressLines.Count % 5 == 0 || ProgressLines.Count <= 5)
        {
            ProgressText = string.Join(Environment.NewLine, ProgressLines);
            return ProgressText;
        }

        return null;
    }

    public string BuildRunSummary(int totalEpochs, int epoch)
    {
        return $"Run summary: Epoch {epoch}/{totalEpochs} | Best val: {(BestValEpoch > 0 ? BestValLoss.ToString("F6") : "n/a")} (ep {BestValEpoch}) | Last train: {LastTrainLoss:F6} | Last val: {(BestValEpoch > 0 ? LastValLoss.ToString("F6") : "n/a")}";
    }

    public static string BuildEpochProgressLine(ProgressInfo p)
    {
        var valText = p.HasValidation ? $"Val: {p.Loss:F6}" : "Val: n/a";
        return $"Epoch {p.Epoch}/{p.TotalEpochs} - Train: {p.TrainLoss:F6} | {valText} | LR: {p.LearningRate:G4} | {p.EpochSeconds:F2}s";
    }

    public void RenderPredictionPoints(bool showCorrectness)
    {
        PredictionPoints.Clear();
        foreach (var p in LastPredictionDetails)
        {
            int colorClass = showCorrectness ? (p.Predicted == p.Label ? 2 : 1) : p.Predicted;
            PredictionPoints.Add((p.X, p.Y, colorClass));
        }
    }

    public static List<(double x, double y, int label)> BuildPredictionPoints(IEnumerable<ScatterPoint> points, bool showCorrectness)
    {
        var result = new List<(double x, double y, int label)>();
        foreach (var p in points)
        {
            int colorClass = showCorrectness ? (p.Predicted == p.Label ? 2 : 1) : p.Predicted;
            result.Add((p.X, p.Y, colorClass));
        }
        return result;
    }

    public bool SelectPredictionSnapshot(int requestedIndex, out int selectedIndex)
    {
        selectedIndex = -1;
        if (PredictionSnapshots.Count == 0) return false;

        selectedIndex = Math.Clamp(requestedIndex, 0, PredictionSnapshots.Count - 1);
        var snap = PredictionSnapshots[selectedIndex];
        LastPredictionDetails.Clear();
        LastPredictionDetails.AddRange(snap.Points);
        return true;
    }

    private void ApplySnapshotSelection(int requestedIndex)
    {
        if (!SelectPredictionSnapshot(requestedIndex, out int selectedIndex)) return;

        if (selectedIndex != _snapshotIndex)
        {
            _snapshotIndex = selectedIndex;
            Raise(nameof(SnapshotIndex));
        }

        SnapshotInfo = $"{selectedIndex + 1}/{PredictionSnapshots.Count}";
    }

    public void SetLastPredictionDetails(IEnumerable<ScatterPoint> points)
    {
        LastPredictionDetails.Clear();
        LastPredictionDetails.AddRange(points);
    }

    public void ClearChartData()
    {
        ValidationLossPoints.Clear();
        BatchLossPoints.Clear();
        PredictionPoints.Clear();
        PredictionSnapshots.Clear();
        LastPredictionDetails.Clear();
        BatchStep = 0;
        SnapshotMaximum = 0;
        SnapshotIndex = 0;
        SnapshotInfo = "0/0";
        EpochMaximum = 1;
        EpochValue = 0;
        BatchMaximum = 1;
        BatchValue = 0;
    }

    public void ClearProgressLines()
    {
        ProgressLines.Clear();
        ProgressText = "";
    }

    public void UpdateRenderedProgress(string text) => ProgressText = text;
    public void SetSnapshotInfo(string text) => SnapshotInfo = text;
    public void SetSnapshotState(int max, int index, string info)
    {
        SnapshotMaximum = Math.Max(0, max);
        int clamped = Math.Clamp(index, 0, Math.Max(0, max));

        if (PredictionSnapshots.Count > 0)
        {
            int selected = Math.Clamp(clamped, 0, PredictionSnapshots.Count - 1);
            if (SnapshotIndex != selected) SnapshotIndex = selected;
            else ApplySnapshotSelection(selected);
        }
        else
        {
            SnapshotIndex = clamped;
            SnapshotInfo = info;
        }
    }

    public void ResetRunMetrics()
    {
        BestValLoss = float.PositiveInfinity;
        BestValEpoch = 0;
        LastTrainLoss = 0;
        LastValLoss = 0;
    }

    public void ResetForRun()
    {
        ClearChartData();
        ResetRunMetrics();
    }
}

public sealed record ProgressUpdate
{
    public string StatusText { get; init; } = "";
    public bool ShouldDraw { get; init; }
    public bool IsEpochCompleted { get; init; }
    public string? RenderedProgressLines { get; init; }
    public string? RunSummary { get; init; }
    public bool SnapshotAdded { get; init; }
    public int SnapshotIndex { get; init; }
    public int SnapshotCount { get; init; }
}
