using System.Collections.ObjectModel;
using System.ComponentModel;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.ViewModels;

public sealed class NetworkViewModel : INotifyPropertyChanged
{
    public ObservableCollection<LayerRow> Layers { get; } = [];
    public ObservableCollection<string> Presets { get; } = new(new[]
    {
        PresetFactory.RecommendedPreset,
        "MLP Small (fast)",
        "MLP Medium",
        "MLP Deep",
        "MLP Wide",
        "Tanh Deep",
        "BatchNorm + MLP",
        "Conv2D (image)"
    });

    private string _networkSummary = "Model map: add layers to see the flow.";
    public string NetworkSummary { get => _networkSummary; private set { if (_networkSummary == value) return; _networkSummary = value; OnPropertyChanged(nameof(NetworkSummary)); } }

    private string _selectedPreset = PresetFactory.RecommendedPreset;
    public string SelectedPreset { get => _selectedPreset; set { if (_selectedPreset == value) return; _selectedPreset = value; PresetHint = PresetFactory.GetPresetHint(value); OnPropertyChanged(nameof(SelectedPreset)); } }

    private string _presetHint = PresetFactory.GetPresetHint(PresetFactory.RecommendedPreset);
    public string PresetHint { get => _presetHint; private set { if (_presetHint == value) return; _presetHint = value; OnPropertyChanged(nameof(PresetHint)); } }

    private int _selectedIndex = -1;
    public int SelectedIndex { get => _selectedIndex; set { if (_selectedIndex == value) return; _selectedIndex = value; OnPropertyChanged(nameof(SelectedIndex)); RaiseLayerCommandStates(); } }

    public event PropertyChangedEventHandler? PropertyChanged;
    private void OnPropertyChanged(string n) => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(n));

    public IDialogService? Dialogs { get; set; }
    public Func<string>? GetDataset { get; set; }
    public Func<int>? GetClassCount { get; set; }
    public Action<NetworkPresetApplication>? PresetApplied { get; set; }
    public Action? ConfigValidationRequested { get; set; }

    public RelayCommand AddLayerCommand { get; }
    public RelayCommand EditLayerCommand { get; }
    public RelayCommand RemoveLayerCommand { get; }
    public RelayCommand MoveUpCommand { get; }
    public RelayCommand MoveDownCommand { get; }
    public RelayCommand ApplyPresetCommand { get; }

    public NetworkViewModel()
    {
        Layers.CollectionChanged += (_, _) =>
        {
            UpdateNetworkMap();
            RaiseLayerCommandStates();
        };
        AddLayerCommand = new RelayCommand(AddLayer);
        EditLayerCommand = new RelayCommand(EditSelectedLayer, () => SelectedIndex >= 0 && SelectedIndex < Layers.Count);
        RemoveLayerCommand = new RelayCommand(RemoveSelectedLayer, () => SelectedIndex >= 0 && SelectedIndex < Layers.Count);
        MoveUpCommand = new RelayCommand(() => MoveSelected(-1), () => SelectedIndex > 0);
        MoveDownCommand = new RelayCommand(() => MoveSelected(1), () => SelectedIndex >= 0 && SelectedIndex < Layers.Count - 1);
        ApplyPresetCommand = new RelayCommand(ApplySelectedPreset);
    }

    private void RaiseLayerCommandStates()
    {
        EditLayerCommand.RaiseCanExecuteChanged();
        RemoveLayerCommand.RaiseCanExecuteChanged();
        MoveUpCommand.RaiseCanExecuteChanged();
        MoveDownCommand.RaiseCanExecuteChanged();
    }

    public LayerRow CreateAddTemplate()
    {
        int suggested = GetSuggestedFeatures();
        return new LayerRow("Dense", Math.Max(1, suggested), Math.Max(1, suggested), "Relu", "He");
    }

    public int GetSuggestedFeatures()
        => Layers.Count > 0 ? NetworkLayoutService.GetLayerOutputSize(Layers[^1]) : 2;

    public int GetSuggestedFeaturesForEdit(int index)
        => index > 0 ? NetworkLayoutService.GetLayerOutputSize(Layers[index - 1]) : Layers[index].InputSize;

    public LayerRow CloneForEdit(int index) => NetworkLayoutService.CloneLayer(Layers[index]);

    public int Add(LayerRow row)
    {
        if (row.Type == "Dense" && Layers.Count > 0)
        {
            var prev = Layers[^1];
            row.InputSize = NetworkLayoutService.GetLayerOutputSize(prev);
        }

        Layers.Add(row);
        int changedIndex = Layers.Count - 1;
        SyncLayerSizes(changedIndex);
        return changedIndex;
    }

    public bool ReplaceAt(int index, LayerRow replacement)
    {
        if (index < 0 || index >= Layers.Count) return false;

        Layers[index] = replacement;
        SyncLayerSizes(index);
        return true;
    }

    public bool RemoveAt(int index)
    {
        if (index < 0 || index >= Layers.Count) return false;

        Layers.RemoveAt(index);
        SyncLayerSizes(Math.Max(0, index - 1));
        return true;
    }

    public int? Move(int index, int direction)
    {
        int newIndex = index + direction;
        if (index < 0 || newIndex < 0 || newIndex >= Layers.Count) return null;

        var item = Layers[index];
        Layers.RemoveAt(index);
        Layers.Insert(newIndex, item);
        SyncLayerSizes(newIndex);
        return newIndex;
    }

    public void ReplaceAll(IEnumerable<LayerRow> layers, int changedIndex = 0, bool syncSizes = true)
    {
        Layers.Clear();
        foreach (var layer in layers) Layers.Add(NetworkLayoutService.CopyLayerRow(layer));

        if (syncSizes) SyncLayerSizes(changedIndex);
        else UpdateNetworkMap();
    }

    public void SyncLayerSizes(int changedIndex)
    {
        NetworkLayoutService.SyncLayerSizes(Layers, changedIndex);
        UpdateNetworkMap();
    }

    public DatasetPreset ApplyDatasetPreset(string dataset, int currentClasses)
    {
        var preset = PresetFactory.CreateDatasetPreset(dataset, currentClasses);
        ReplaceAll(preset.Layers);
        return preset;
    }

    public NamedNetworkPreset ApplyNamedNetworkPreset(string dataset, string preset, int classCount)
    {
        var namedPreset = PresetFactory.CreateNamedNetworkPreset(dataset, preset, classCount);
        ReplaceAll(namedPreset.Layers);
        return namedPreset;
    }

    public void UpdateNetworkMap()
    {
        NetworkSummary = BuildNetworkSummary(Layers);
    }

    public void AddLayer()
    {
        var template = CreateAddTemplate();
        var suggested = GetSuggestedFeatures();
        var result = Dialogs?.EditLayer(template, suggested, "Add Layer");
        if (result == null) return;
        SelectedIndex = Add(result);
    }

    public void EditSelectedLayer()
    {
        int i = SelectedIndex;
        if (i < 0 || i >= Layers.Count) { Dialogs?.ShowInfo("Select a layer to edit.", "Network"); return; }
        var suggested = GetSuggestedFeaturesForEdit(i);
        var result = Dialogs?.EditLayer(CloneForEdit(i), suggested, "Edit Layer");
        if (result == null) return;
        ReplaceAt(i, result);
        SelectedIndex = i;
    }

    public void RemoveSelectedLayer()
    {
        int idx = SelectedIndex;
        RemoveAt(idx);
        if (Layers.Count == 0) SelectedIndex = -1;
        else SelectedIndex = Math.Clamp(idx, 0, Layers.Count - 1);
    }

    public void MoveSelected(int dir)
    {
        if (Move(SelectedIndex, dir) is int newIdx) SelectedIndex = newIdx;
    }

    public void ApplySelectedPreset()
    {
        var dataset = GetDataset?.Invoke() ?? "Spiral";
        var preset = SelectedPreset ?? PresetFactory.RecommendedPreset;

        if (preset == PresetFactory.RecommendedPreset)
        {
            var rec = ApplyDatasetPreset(dataset, GetClassCount?.Invoke() ?? 3);
            PresetApplied?.Invoke(new NetworkPresetApplication(
                $"Recommended preset applied for {dataset}.",
                NetworkPresetFollowUp.DatasetDefaults));
            ConfigValidationRequested?.Invoke();
            return;
        }

        var blockingMessage = PresetFactory.GetNamedPresetBlockingMessage(dataset, preset);
        if (blockingMessage != null)
        {
            Dialogs?.ShowInfo(blockingMessage, "Preset");
            return;
        }

        if (preset == PresetFactory.Conv2DImagePreset)
        {
            ApplyDatasetPreset(dataset, GetClassCount?.Invoke() ?? 3);
            PresetApplied?.Invoke(new NetworkPresetApplication(
                $"Conv2D image preset applied for {dataset}.",
                NetworkPresetFollowUp.DatasetDefaults));
            ConfigValidationRequested?.Invoke();
            return;
        }

        int classCount = Math.Max(2, GetClassCount?.Invoke() ?? 3);
        var named = ApplyNamedNetworkPreset(dataset, preset, classCount);
        PresetApplied?.Invoke(new NetworkPresetApplication(
            $"Preset '{preset}' applied for {dataset}.",
            NetworkPresetFollowUp.NamedNetworkPreset,
            named));
        ConfigValidationRequested?.Invoke();
    }

    public static string BuildNetworkSummary(IReadOnlyList<LayerRow> layers)
    {
        if (layers.Count == 0)
            return "Model map: add layers to see the flow.";

        var parts = new List<string> { $"Input({layers[0].InputSize})" };
        foreach (var l in layers)
        {
            parts.Add(l.Type switch
            {
                "BatchNorm" => $"BatchNorm({l.OutputSize}, m={l.Momentum:0.##})",
                "Dropout" => $"Dropout({l.DropoutRate:0.##})",
                _ => $"Dense({l.InputSize}->{l.OutputSize}, {l.Activation})"
            });
        }
        parts.Add("Loss");
        return "Model map: " + string.Join("  ->  ", parts);
    }
}

public enum NetworkPresetFollowUp
{
    None,
    NamedNetworkPreset,
    DatasetDefaults
}

public sealed record NetworkPresetApplication(
    string Status,
    NetworkPresetFollowUp FollowUp,
    NamedNetworkPreset? NamedPreset = null);
