using HyperAI.Core.Data.Datasets;
using HyperAI.Core.NeuralNetworks;
using HyperAI.Core.NeuralNetworks.Factory;
using HyperAI.Core.Trainings.Evaluators;
using HyperAI.Core.Trainings.Trainers;
using HyperAI_WPF.Charts;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;
using HyperAI_WPF.ViewModels;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.Optimizers;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Microsoft.Win32;
using System.Collections.ObjectModel;
using System.IO;
using System.Windows;
using System.Windows.Threading;

namespace HyperAI_WPF;

public partial class MainWindow : Window, ITrainingRunUi
{
    private readonly DispatcherTimer _logTimer;
    private readonly GridColumnsEditor _gridColumnsEditor = new();
    private readonly IDialogService _dialogs;
    private readonly MainWindowViewModel _viewModel;
    private readonly HistoryViewModel _historyViewModel;
    private readonly LogsViewModel _logsViewModel;
    private readonly NetworkViewModel _networkViewModel;
    private readonly DatasetViewModel _datasetViewModel;
    private readonly TrainingViewModel _trainingViewModel;
    private readonly ProgressViewModel _progressViewModel;
    private readonly ResultsViewModel _resultsViewModel;
    private readonly TestViewModel _testViewModel;
    private readonly TrainingConfigurationViewModel _trainingConfigurationViewModel;
    private readonly TrainingRunCoordinator _runCoordinator;
    private readonly PresetApplicationService _presets;
    private readonly DatasetPreviewService _datasetPreview = new();
    private string? _pendingInitialNetworkFile;
    private string? _continueNetworkFile;

    public ObservableCollection<LayerRow> Layers => _networkViewModel.Layers;
    public ObservableCollection<LogRow> InfoLogs => _logsViewModel.InfoLogs;
    public ObservableCollection<LogRow> DebugLogs => _logsViewModel.DebugLogs;
    public ObservableCollection<LogRow> TraceLogs => _logsViewModel.TraceLogs;
    public ObservableCollection<LogRow> ErrorLogs => _logsViewModel.ErrorLogs;
    public ObservableCollection<LogRow> VisibleLogs => _logsViewModel.VisibleLogs;
    public ObservableCollection<RunHistoryRow> RunHistory => _historyViewModel.History;

    public MainWindow()
    {
        InitializeComponent();
        _dialogs = new DialogService(this);

        _viewModel = new MainWindowViewModel(
            RunAsync,
            ContinueTrainingAsync,
            Stop,
            ResetDefaults,
            ClearChart,
            ClearLogs,
            SaveConfig,
            LoadConfig,
            ExportResult);
        _historyViewModel = _viewModel.History;
        _logsViewModel = _viewModel.Logs;
        _networkViewModel = _viewModel.Network;
        _datasetViewModel = _viewModel.Dataset;
        _trainingViewModel = _viewModel.Training;
        _progressViewModel = _viewModel.Progress;
        _resultsViewModel = _viewModel.Results;
        _testViewModel = _viewModel.Test;
        _trainingConfigurationViewModel = _viewModel.TrainingConfiguration;
        _presets = new PresetApplicationService(
            _networkViewModel,
            _datasetViewModel,
            _trainingConfigurationViewModel);
        _runCoordinator = new TrainingRunCoordinator(
            _viewModel,
            _trainingViewModel,
            _progressViewModel,
            _resultsViewModel,
            _historyViewModel,
            _logsViewModel,
            _networkViewModel,
            _dialogs,
            this,
            CaptureUiConfig);

        DataContext = _viewModel;

        LogsView.ColumnsRequested = anchor => _gridColumnsEditor.ShowColumnsEditor(LogsView.GridLogsView, anchor, () => _gridColumnsEditor.Save(LogsView.GridLogsView, HistoryView.GridHistoryView));
        _networkViewModel.Dialogs = _dialogs;
        _networkViewModel.GetDataset = () => _datasetViewModel.SelectedDataset;
        _networkViewModel.GetClassCount = () => _datasetViewModel.SpiralClasses;
        _networkViewModel.ConfigValidationRequested = UpdateConfigValidation;
        _datasetViewModel.DrawCustomDatasetRequested = ShowDrawDatasetDialog;
        _presets.AttachNetworkPresetWorkflow(SetStatus);
        _trainingViewModel.StateChanged += OnRunStateChanged;
        _historyViewModel.LoadRequested += RestoreHistoryRun;
        _networkViewModel.Layers.CollectionChanged += (_, _) => ClearTrainedNetwork();
        _testViewModel.BrowseWeightsRequested = BrowseWeights;
        _testViewModel.UseSelectedHistoryRequested = UseSelectedHistoryWeights;
        _testViewModel.EvaluateRequested = EvaluateNetworkAsync;
        _historyViewModel.LoadFromDisk();
        RestoreLatestTestWeights();
        _gridColumnsEditor.Load(LogsView.GridLogsView, HistoryView.GridHistoryView);

        WireConfigViewModelEvents();

        _presets.ApplyDatasetPreset("Spiral");

        _logTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(200) };
        _logTimer.Tick += (_, _) => FlushLogs();
        _logTimer.Start();
        Loaded += (_, _) => TryAutoPreview();
        Closed += (_, _) => { _logTimer.Stop(); _trainingViewModel.CancelAndDispose(); };
    }
    private void WireConfigViewModelEvents()
    {
        // VM -> behavior (primary path)
        _datasetViewModel.PropertyChanged += (_, e) =>
        {
            if (!IsLoaded) return;
            if (e.PropertyName == nameof(DatasetViewModel.SelectedDataset) || e.PropertyName == nameof(DatasetViewModel.Difficulty))
            {
                var dataset = _datasetViewModel.SelectedDataset ?? "Spiral";
                _datasetViewModel.SuppressPreview = true;
                try { _presets.ApplyDatasetDefaults(dataset); }
                finally { _datasetViewModel.SuppressPreview = false; }
                UpdateConfigValidation();
                TryAutoPreview();
                return;
            }
            if (e.PropertyName is nameof(DatasetViewModel.SpiralSamples) or nameof(DatasetViewModel.SpiralClasses)
                or nameof(DatasetViewModel.SpiralSeed) or nameof(DatasetViewModel.ValidationSplit) or nameof(DatasetViewModel.CustomPath))
            {
                if (_datasetViewModel.SuppressPreview) return;
                TryAutoPreview();
                UpdateConfigValidation();
            }
        };

        _trainingConfigurationViewModel.PropertyChanged += (_, e) =>
        {
            if (!IsLoaded) return;
            if (e.PropertyName is nameof(TrainingConfigurationViewModel.IsAdamSelected)
                or nameof(TrainingConfigurationViewModel.IsRegularizationEnabled)
                or nameof(TrainingConfigurationViewModel.IsSchedulerEnabled))
                return;
            UpdateConfigValidation();
        };
    }


    private void TryAutoPreview()
    {
        try { DashboardView.RenderDatasetPreview(_datasetPreview.Build(CaptureUiConfig())); }
        catch { /* best-effort preview */ }
    }

    private void ClearLogs()
    {
        _logsViewModel.ClearLogs();
        _progressViewModel.ClearProgressLines();
        LogsView.Refresh();
    }

    private void SetStatus(string text) => _viewModel.StatusText = text;

    private void OnRunStateChanged(RunState state, string? status)
    {
        _viewModel.RaiseCommandStatesChanged();
        if (state == RunState.Completed &&
            _runCoordinator.LastSavedNetworkFile is { } networkFile &&
            File.Exists(networkFile))
        {
            SetTrainedNetwork(networkFile);
        }
        SetStatus(status ?? state.ToString());
    }

    private void SetTrainedNetwork(string networkFile)
    {
        _continueNetworkFile = networkFile;
        _viewModel.HasTrainedNetwork = true;
    }

    private void ClearTrainedNetwork()
    {
        _continueNetworkFile = null;
        _viewModel.HasTrainedNetwork = false;
    }

    private async Task ContinueTrainingAsync()
    {
        if (string.IsNullOrWhiteSpace(_continueNetworkFile) || !File.Exists(_continueNetworkFile))
        {
            ClearTrainedNetwork();
            _dialogs.ShowWarning("Train a network or load a saved run with weights before continuing.", "Continue Training");
            return;
        }

        _pendingInitialNetworkFile = _continueNetworkFile;
        await RunAsync();
    }

    private void Stop() => _trainingViewModel.Stop();
    // Log filtering/rendering is handled by LogsView.


    private void ClearChart()
    {
        ClearChartData();
        DrawChart();
    }

    private void ClearChartData()
    {
        _progressViewModel.ClearChartData();
        DrawPredictionChart();
    }

    private void DrawChart() => DashboardView.DrawChart();

    private void DrawPredictionChart() => DashboardView.DrawPredictionChart();

    private Task RunAsync()
    {
        var initialNetworkFile = _pendingInitialNetworkFile;
        _pendingInitialNetworkFile = null;
        return _runCoordinator.RunAsync(initialNetworkFile);
    }

    private void RestoreHistoryRun(RunHistoryRow row)
    {
        try
        {
            if (!TryRestoreHistoryRun(row)) return;
            var networkPath = _historyViewModel.ResolveNetworkPath(row);
            if (networkPath != null) SetTrainedNetwork(networkPath);
            else ClearTrainedNetwork();
            SetStatus(networkPath == null
                ? $"Restored settings from {row.Dataset}. This run has no saved weights."
                : $"Restored {row.Dataset} network. Use Continue Training to keep training its saved weights.");
        }
        catch (Exception ex)
        {
            ShowLogsWithWarnings();
            _dialogs.ShowError(ex.Message, "Load run failed");
        }
    }

    /// <summary>
    /// Restores a history row's dataset, layer structure, and training settings and
    /// points the next run at its saved weights.
    /// </summary>
    private bool TryRestoreHistoryRun(RunHistoryRow row)
    {
        if (row.Config == null)
        {
            _dialogs.ShowWarning("This run has no saved configuration to restore.", "History");
            return false;
        }

        ApplyUiConfig(row.Config);
        TryAutoPreview();
        _pendingInitialNetworkFile = _historyViewModel.ResolveNetworkPath(row);
        return true;
    }

    private void ShowDrawDatasetDialog()
    {
        var dialog = new DrawDatasetDialog { Owner = this };
        if (dialog.ShowDialog() != true) return;

        var points = DrawnDatasetStore.Load();
        int classCount = Math.Max(2, DrawnDatasetStore.GetClassCount(points));
        bool alreadySelected = _datasetViewModel.SelectedDataset == DrawnDatasetStore.DatasetName;
        bool classesChanged = _datasetViewModel.SpiralClasses != classCount;

        _datasetViewModel.SpiralClasses = classCount;
        _datasetViewModel.SelectedDataset = DrawnDatasetStore.DatasetName;

        if (!alreadySelected || classesChanged)
        {
            // Match the network, loss, and output count to the drawn class count.
            _presets.ApplyRecommendedPreset(DrawnDatasetStore.DatasetName);
        }

        TryAutoPreview();
        UpdateConfigValidation();

        SetStatus($"Custom dataset saved with {points.Count} points across {classCount} class" +
                  (classCount == 1 ? "" : "es") + ". " +
                  (!alreadySelected || classesChanged
                      ? "A matching network preset was applied and the preview refreshed."
                      : "The preview was refreshed; keep your current network or re-apply a preset."));
    }

    private void RestoreLatestTestWeights()
    {
        foreach (var row in _historyViewModel.History)
        {
            var path = _historyViewModel.ResolveNetworkPath(row);
            if (path == null) continue;
            _testViewModel.NetworkFile = path;
            return;
        }
    }

    private string? BrowseWeights()
        => _dialogs.OpenFile("Saved network (*.json)|*.json|All files (*.*)|*.*");

    private string? UseSelectedHistoryWeights()
    {
        var row = _historyViewModel.SelectedRow;
        if (row == null)
        {
            _dialogs.ShowWarning("Select a run in the History tab first.", "Test");
            return null;
        }

        var path = _historyViewModel.ResolveNetworkPath(row);
        if (path == null)
        {
            _dialogs.ShowWarning("That run has no saved weights.", "Test");
            return null;
        }
        return path;
    }

    private async Task EvaluateNetworkAsync()
    {
        var networkFile = _testViewModel.NetworkFile.Trim();
        if (!File.Exists(networkFile))
        {
            _dialogs.ShowWarning("Choose a saved network weights file first.", "Test");
            return;
        }

        try
        {
            var result = await NetworkEvaluationService.EvaluateAsync(CaptureUiConfig(), networkFile);
            _testViewModel.SetResult(result);
            MainTabs.SelectedItem = TabTest;
            TestView.UpdateLayout();
            ChartRenderer.DrawScatter(TestView.PlotTestView, "", result.Predictions, showLegend: false);
            SetStatus($"Test complete: {result.Accuracy:P2} accuracy on {result.DatasetName}.");
        }
        catch (Exception ex)
        {
            _testViewModel.SetStatus("Evaluation failed: " + ex.Message);
            ShowLogsWithWarnings();
            _dialogs.ShowError(ex.Message, "Test network failed");
        }
    }

    void ITrainingRunUi.ShowLogsWithWarnings() => ShowLogsWithWarnings();

    private void ShowLogsWithWarnings()
    {
        MainTabs.SelectedItem = TabLogs;
        _logsViewModel.ShowWarnErr = true;
        LogsView.Refresh();
    }

    void ITrainingRunUi.RefreshLogs() => LogsView.Refresh();
    void ITrainingRunUi.ClearPredictionChart() => DrawPredictionChart();
    void ITrainingRunUi.DrawChart() => DrawChart();
    void ITrainingRunUi.RenderPredictionPoints() => DashboardView.RenderPredictionPoints();

    private void ResetDefaults()
    {
        _pendingInitialNetworkFile = null;
        ClearTrainedNetwork();
        _presets.ResetToDefaults();
        UpdateConfigValidation();
        SetStatus("Defaults restored.");
    }

    private void UpdateConfigValidation()
    {
        try
        {
            var ui = CaptureUiConfig();
            var issues = RunConfigValidator.Validate(ui);
            if (issues.Count == 0)
            {
                _viewModel.ConfigValidationText = "Config looks good.";
                _viewModel.ConfigValidationForeground = "#2E7D32";
            }
            else
            {
                _viewModel.ConfigValidationText = "Config issues: " + string.Join(" | ", issues);
                _viewModel.ConfigValidationForeground = "#B71C1C";
            }
        }
        catch (Exception ex)
        {
            _viewModel.ConfigValidationText = "Config parse error: " + ex.Message;
            _viewModel.ConfigValidationForeground = "#B71C1C";
        }
    }


    private UiRunConfig CaptureUiConfig()
    {
        return _trainingConfigurationViewModel.Capture(
            new RunConfigCapture
            {
                Dataset = _datasetViewModel.SelectedDataset,
                SpiralSamples = _datasetViewModel.SpiralSamples,
                SpiralClasses = _datasetViewModel.SpiralClasses,
                SpiralSeed = _datasetViewModel.SpiralSeed,
                Difficulty = _datasetViewModel.Difficulty,
                CustomPath = _datasetViewModel.CustomPath,
                ValidationSplit = _datasetViewModel.ValidationSplit,
                BatchSize = _trainingConfigurationViewModel.BatchSize,
                Epochs = _trainingConfigurationViewModel.Epochs,
                LearningRate = _trainingConfigurationViewModel.LearningRate,
                EarlyStop = _trainingConfigurationViewModel.EarlyStop,
                EarlyStopPatience = _trainingConfigurationViewModel.EarlyStopPatience,
                EarlyStopMinDelta = _trainingConfigurationViewModel.EarlyStopMinDelta,
                Optimizer = _trainingConfigurationViewModel.Optimizer,
                Loss = _trainingConfigurationViewModel.Loss,
                AdamBeta1 = _trainingConfigurationViewModel.AdamBeta1,
                AdamBeta2 = _trainingConfigurationViewModel.AdamBeta2,
                GradientClip = _trainingConfigurationViewModel.GradientClip,
                UseBatchArena = _trainingConfigurationViewModel.UseBatchArena,
                Regularization = _trainingConfigurationViewModel.Regularization,
                RegularizationLambda = _trainingConfigurationViewModel.RegularizationLambda,
                Scheduler = _trainingConfigurationViewModel.Scheduler,
                SchedulerDecayRate = _trainingConfigurationViewModel.SchedulerDecayRate,
                SchedulerDecaySteps = _trainingConfigurationViewModel.SchedulerDecaySteps,
                EnableCheckpointing = _trainingConfigurationViewModel.EnableCheckpointing,
                CheckpointDirectory = _trainingConfigurationViewModel.CheckpointDirectory,
                CheckpointInterval = _trainingConfigurationViewModel.CheckpointInterval
            },
            Layers);
    }

    private void FlushLogs() => LogsView.FlushFromSink();

    private void ExportResult()
    {
        try
        {
            if (!_resultsViewModel.CanExport)
            {
                _dialogs.ShowInfo("No completed training result to export yet.", "Export Result");
                return;
            }
            var fileName = _dialogs.SaveFile("JSON report (*.json)|*.json|All files (*.*)|*.*", "hyperai-run-result.json");
            if (fileName == null) return;

            _resultsViewModel.SaveExport(fileName, _progressViewModel.LastPredictionDetails);
            SetStatus("Result exported.");
        }
        catch (Exception ex)
        {
            ShowLogsWithWarnings();
            _dialogs.ShowError(ex.Message, "Export failed");
        }
    }
    private void SaveConfig()
    {
        try
        {
            var fileName = _dialogs.SaveFile("JSON config (*.json)|*.json|All files (*.*)|*.*", "hyperai-run-config.json");
            if (fileName == null) return;
            var cfg = CaptureUiConfig();
            _trainingConfigurationViewModel.SaveConfig(cfg, fileName);
            SetStatus("Config saved.");
        }
        catch (Exception ex)
        {
            ShowLogsWithWarnings();
            _dialogs.ShowError(ex.Message, "Save config failed");
        }
    }

    private void LoadConfig()
    {
        try
        {
            var fileName = _dialogs.OpenFile("JSON config (*.json)|*.json|All files (*.*)|*.*");
            if (fileName == null) return;
            var cfg = _trainingConfigurationViewModel.LoadConfig(fileName);
            _pendingInitialNetworkFile = null;
            ClearTrainedNetwork();
            ApplyUiConfig(cfg);
            SetStatus("Config loaded.");
        }
        catch (Exception ex)
        {
            ShowLogsWithWarnings();
            _dialogs.ShowError(ex.Message, "Load config failed");
        }
    }

    private void ApplyUiConfig(UiRunConfig cfg)
    {
        _trainingConfigurationViewModel.Apply(
            cfg,
            _datasetViewModel,
            layers => _networkViewModel.ReplaceAll(layers),
            _presets.ApplyDatasetDefaults);
        UpdateConfigValidation();
    }
}
