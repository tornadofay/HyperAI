using System.Collections.ObjectModel;
using System.ComponentModel;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.ViewModels;

/// <summary>
/// State for the Test tab: evaluate the current trained network against a
/// dataset selected inside the tab, with no saved-file browsing.
/// </summary>
public sealed class TestViewModel : INotifyPropertyChanged
{
    private string _selectedDataset = "Spiral";
    private string _resultText = "";
    private string _statusText = "Train a network or load a saved run, then test it here.";
    private bool _hasCurrentNetwork;
    private string? _datasetIssue;

    public ObservableCollection<string> Datasets { get; } = new(TestDatasetCatalog.Datasets);

    public event PropertyChangedEventHandler? PropertyChanged;
    private void OnPropertyChanged(string name) => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));

    public string SelectedDataset
    {
        get => _selectedDataset;
        set
        {
            if (_selectedDataset == value) return;
            _selectedDataset = value ?? "";
            OnPropertyChanged(nameof(SelectedDataset));
            RefreshDatasetState();
        }
    }

    public bool HasCurrentNetwork
    {
        get => _hasCurrentNetwork;
        private set
        {
            if (_hasCurrentNetwork == value) return;
            _hasCurrentNetwork = value;
            OnPropertyChanged(nameof(HasCurrentNetwork));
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
    public int[,] Confusion { get; private set; } = new int[0, 0];
    public int[] ClassCounts { get; private set; } = [];
    public float[] PerClassAccuracy { get; private set; } = [];
    public NetworkEvaluationResult? LastResult { get; private set; }

    public AsyncRelayCommand EvaluateCommand { get; }

    /// <summary>Runs the evaluation; assigned by the window because it needs the current config.</summary>
    public Func<Task>? EvaluateRequested { get; set; }

    /// <summary>Returns why the selected dataset is incompatible with the current network, or null.</summary>
    public Func<string, string?>? ValidateDatasetRequested { get; set; }

    public TestViewModel()
    {
        EvaluateCommand = new AsyncRelayCommand(EvaluateAsync, () => HasCurrentNetwork && _datasetIssue == null);
    }

    /// <summary>Called by the window when training completes, a run is loaded, or the network is cleared.</summary>
    public void SetCurrentNetwork(bool available, string? dataset = null)
    {
        if (dataset != null && Datasets.Contains(dataset) && _selectedDataset != dataset)
        {
            _selectedDataset = dataset;
            OnPropertyChanged(nameof(SelectedDataset));
        }
        HasCurrentNetwork = available;
        RefreshDatasetState();
    }

    public void SetStatus(string text) => StatusText = text;

    public void SetResult(NetworkEvaluationResult result)
    {
        LastResult = result;
        ResultText = result.Summary;
        Predictions = result.Predictions;
        Confusion = result.Confusion;
        ClassCounts = result.ClassCounts;
        PerClassAccuracy = result.PerClassAccuracy;
        StatusText = $"Tested {result.DatasetName}: {result.Accuracy:P2} accuracy ({result.Correct}/{result.TotalSamples}).";
    }

    public void ClearResult()
    {
        LastResult = null;
        ResultText = "";
        Predictions = [];
        Confusion = new int[0, 0];
        ClassCounts = [];
        PerClassAccuracy = [];
        RefreshDatasetState();
    }

    private void RefreshDatasetState()
    {
        _datasetIssue = HasCurrentNetwork ? ValidateDatasetRequested?.Invoke(_selectedDataset) : null;

        if (!HasCurrentNetwork)
            StatusText = "Train a network or load a saved run, then test it here.";
        else if (_datasetIssue != null)
            StatusText = _datasetIssue;
        else
            StatusText = $"Ready to test the current network on {SelectedDataset}.";

        EvaluateCommand.RaiseCanExecuteChanged();
    }

    private async Task EvaluateAsync()
    {
        if (EvaluateRequested == null) return;
        await EvaluateRequested();
    }
}
