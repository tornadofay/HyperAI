using System.ComponentModel;

namespace HyperAI_WPF.ViewModels;

public sealed class MainWindowViewModel : INotifyPropertyChanged
{
    public NetworkViewModel Network { get; } = new();
    public DatasetViewModel Dataset { get; } = new();
    public TrainingViewModel Training { get; } = new();
    public ProgressViewModel Progress { get; } = new();
    public LogsViewModel Logs { get; } = new();
    public HistoryViewModel History { get; } = new();
    public ResultsViewModel Results { get; } = new();
    public TestViewModel Test { get; } = new();
    public TrainingConfigurationViewModel TrainingConfiguration { get; } = new();

    private string _configValidationText = "Ready.";
    public string ConfigValidationText { get => _configValidationText; set { if (_configValidationText == value) return; _configValidationText = value; OnPropertyChanged(nameof(ConfigValidationText)); } }

    private string _configValidationForeground = "#2E7D32";
    public string ConfigValidationForeground { get => _configValidationForeground; set { if (_configValidationForeground == value) return; _configValidationForeground = value; OnPropertyChanged(nameof(ConfigValidationForeground)); } }

    private string _runSummaryText = "Run summary: (no runs yet)";
    public string RunSummaryText { get => _runSummaryText; set { if (_runSummaryText == value) return; _runSummaryText = value; OnPropertyChanged(nameof(RunSummaryText)); } }

    private string _statusText = "Ready";
    public string StatusText { get => _statusText; set { if (_statusText == value) return; _statusText = value; OnPropertyChanged(nameof(StatusText)); } }

    private bool _hasTrainedNetwork;
    /// <summary>True when saved weights exist for the network in the current session.</summary>
    public bool HasTrainedNetwork
    {
        get => _hasTrainedNetwork;
        set
        {
            if (_hasTrainedNetwork == value) return;
            _hasTrainedNetwork = value;
            OnPropertyChanged(nameof(HasTrainedNetwork));
            ContinueTrainingCommand.RaiseCanExecuteChanged();
        }
    }

    public AsyncRelayCommand RunCommand { get; }
    public AsyncRelayCommand ContinueTrainingCommand { get; }
    public RelayCommand StopCommand { get; }
    public RelayCommand ResetDefaultsCommand { get; }
    public RelayCommand ClearChartCommand { get; }
    public RelayCommand ClearLogsCommand { get; }
    public RelayCommand SaveConfigCommand { get; }
    public RelayCommand LoadConfigCommand { get; }
    public RelayCommand ExportResultCommand { get; }

    public event PropertyChangedEventHandler? PropertyChanged;
    private void OnPropertyChanged(string n) => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(n));

    public MainWindowViewModel(
        Func<Task> run,
        Func<Task> continueTraining,
        Action stop,
        Action resetDefaults,
        Action clearChart,
        Action clearLogs,
        Action saveConfig,
        Action loadConfig,
        Action exportResult)
    {
        RunCommand = new AsyncRelayCommand(run, () => Training.CanRun);
        ContinueTrainingCommand = new AsyncRelayCommand(continueTraining, () => HasTrainedNetwork && Training.CanRun);
        StopCommand = new RelayCommand(stop, () => Training.CanStop);
        ResetDefaultsCommand = new RelayCommand(resetDefaults);
        ClearChartCommand = new RelayCommand(clearChart);
        ClearLogsCommand = new RelayCommand(clearLogs);
        SaveConfigCommand = new RelayCommand(saveConfig);
        LoadConfigCommand = new RelayCommand(loadConfig);
        ExportResultCommand = new RelayCommand(exportResult, () => Results.CanExport);
    }

    public void RaiseCommandStatesChanged()
    {
        RunCommand.RaiseCanExecuteChanged();
        ContinueTrainingCommand.RaiseCanExecuteChanged();
        StopCommand.RaiseCanExecuteChanged();
        ExportResultCommand.RaiseCanExecuteChanged();
    }
}
