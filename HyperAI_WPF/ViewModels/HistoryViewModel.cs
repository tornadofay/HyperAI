using System.IO;
using System.Collections.ObjectModel;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.ViewModels;

public sealed class HistoryViewModel
{
    public const int MaxRows = 50;

    private readonly string? _storePath;
    private bool _loadingHistory;

    public ObservableCollection<RunHistoryRow> History { get; } = [];
    public RelayCommand ClearHistoryCommand { get; }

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
        History.CollectionChanged += (_, _) => SaveToDisk();
        ClearHistoryCommand = new RelayCommand(ClearHistory);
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
