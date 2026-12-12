using System.ComponentModel;
using System.IO;
using System.Collections.ObjectModel;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.ViewModels;

public sealed class HistoryViewModel : INotifyPropertyChanged
{
    public const int MaxRows = 50;

    private readonly string? _storePath;
    private bool _loadingHistory;
    private RunHistoryRow? _selectedRow;

    public ObservableCollection<RunHistoryRow> History { get; } = [];
    public RelayCommand ClearHistoryCommand { get; }
    public RelayCommand LoadSelectedCommand { get; }
    public RelayCommand ContinueTrainingCommand { get; }

    /// <summary>Raised when the user wants to restore a row's network and settings.</summary>
    public event Action<RunHistoryRow>? LoadRequested;

    /// <summary>Raised when the user wants to keep training a row's saved network.</summary>
    public event Action<RunHistoryRow>? ContinueRequested;

    public event PropertyChangedEventHandler? PropertyChanged;

    public RunHistoryRow? SelectedRow
    {
        get => _selectedRow;
        set
        {
            if (ReferenceEquals(_selectedRow, value)) return;
            _selectedRow = value;
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(SelectedRow)));
            RaiseCommandStates();
        }
    }

    /// <summary>Folder containing the history file and its saved network weights.</summary>
    public string HistoryDirectory
    {
        get
        {
            var path = _storePath ?? RunHistoryStore.DefaultFilePath;
            return Path.GetDirectoryName(path) ?? AppDataPaths.HistoryDirectory;
        }
    }

    public string? ResolveNetworkPath(RunHistoryRow row)
        => TrainedNetworkStore.Resolve(HistoryDirectory, row.NetworkFile);

    public HistoryViewModel(string? storePath = null)
    {
        _storePath = storePath;
        History.CollectionChanged += (_, _) =>
        {
            SaveToDisk();
            RaiseCommandStates();
        };
        ClearHistoryCommand = new RelayCommand(ClearHistory);
        LoadSelectedCommand = new RelayCommand(LoadSelected, () => SelectedRow?.Config != null);
        ContinueTrainingCommand = new RelayCommand(ContinueSelected, () => SelectedRow is { Config: not null } row && ResolveNetworkPath(row) != null);
    }

    private void RaiseCommandStates()
    {
        LoadSelectedCommand.RaiseCanExecuteChanged();
        ContinueTrainingCommand.RaiseCanExecuteChanged();
    }

    private void LoadSelected()
    {
        if (SelectedRow is { } row) LoadRequested?.Invoke(row);
    }

    private void ContinueSelected()
    {
        if (SelectedRow is { } row) ContinueRequested?.Invoke(row);
    }

    public void AddHistoryRow(UiRunConfig ui, string status, float valLoss, float accuracy, string note)
    {
        History.Insert(0, TrainingViewModel.CreateHistoryRow(ui, status, valLoss, accuracy, note));
        while (History.Count > MaxRows) History.RemoveAt(History.Count - 1);
    }

    public void AddHistoryRow(RunHistoryRow row)
    {
        History.Insert(0, row);
        while (History.Count > MaxRows) History.RemoveAt(History.Count - 1);
    }

    public void ClearHistory() => History.Clear();

    public void LoadFromDisk()
    {
        _loadingHistory = true;
        SelectedRow = null;
        try
        {
            if (RunHistoryStore.TryLoad(_storePath, out var items))
            {
                History.Clear();
                foreach (var item in items) History.Add(item);
            }
        }
        finally { _loadingHistory = false; }
    }

    public void SaveToDisk()
    {
        if (_loadingHistory) return;
        RunHistoryStore.Save(History, _storePath);
    }
}
