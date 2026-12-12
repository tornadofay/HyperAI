using System.ComponentModel;
using System.IO;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.ViewModels;

/// <summary>
/// State for the Test tab: choose saved weights and evaluate them against the
/// dataset currently configured on the Dataset tab.
/// </summary>
public sealed class TestViewModel : INotifyPropertyChanged
{
    private string _networkFile = "";
    private string _resultText = "";
    private string _statusText = "Choose saved weights, then evaluate the current dataset.";

    public event PropertyChangedEventHandler? PropertyChanged;
    private void OnPropertyChanged(string name) => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));

    public string NetworkFile
    {
        get => _networkFile;
        set
        {
            if (_networkFile == value) return;
            _networkFile = value ?? "";
            OnPropertyChanged(nameof(NetworkFile));
            EvaluateCommand.RaiseCanExecuteChanged();
        }
    }

    public string ResultText
    {
        get => _resultText;
        private set
        {
            if (_resultText == value) return;
            _resultText = value;
            OnPropertyChanged(nameof(ResultText));
        }
    }

    public string StatusText
    {
        get => _statusText;
        private set
        {
            if (_statusText == value) return;
            _statusText = value;
            OnPropertyChanged(nameof(StatusText));
        }
    }

    public IReadOnlyList<ScatterPoint> Predictions { get; private set; } = [];

    public AsyncRelayCommand EvaluateCommand { get; }
    public RelayCommand BrowseWeightsCommand { get; }
    public RelayCommand UseSelectedHistoryCommand { get; }

    /// <summary>Shows a file picker and returns the selected weights path, or null.</summary>
    public Func<string?>? BrowseWeightsRequested { get; set; }

    /// <summary>Returns the selected history run's weights path, or null.</summary>
    public Func<string?>? UseSelectedHistoryRequested { get; set; }

    /// <summary>Runs the evaluation; assigned by the window because it needs the current config.</summary>
    public Func<Task>? EvaluateRequested { get; set; }

    public TestViewModel()
    {
        EvaluateCommand = new AsyncRelayCommand(EvaluateAsync, () => File.Exists(NetworkFile));
        BrowseWeightsCommand = new RelayCommand(BrowseWeights);
        UseSelectedHistoryCommand = new RelayCommand(UseSelectedHistory);
    }

    private async Task EvaluateAsync()
    {
        if (EvaluateRequested == null) return;
        await EvaluateRequested();
    }

    private void BrowseWeights()
    {
        var path = BrowseWeightsRequested?.Invoke();
        if (string.IsNullOrWhiteSpace(path)) return;

        NetworkFile = path;
        StatusText = $"Using weights: {Path.GetFileName(path)}";
    }

    private void UseSelectedHistory()
    {
        var path = UseSelectedHistoryRequested?.Invoke();
        if (string.IsNullOrWhiteSpace(path)) return;

        NetworkFile = path;
        StatusText = $"Using weights from the selected history run: {Path.GetFileName(path)}";
    }

    public void SetStatus(string text) => StatusText = text;

    public void SetResult(NetworkEvaluationResult result)
    {
        ResultText = result.Summary;
        Predictions = result.Predictions;
        StatusText = $"Evaluated {result.DatasetName}: {result.Accuracy:P2} accuracy ({result.Correct}/{result.TotalSamples}).";
    }

    public void ClearResult()
    {
        ResultText = "";
        Predictions = [];
        StatusText = "Choose saved weights, then evaluate the current dataset.";
    }
}
