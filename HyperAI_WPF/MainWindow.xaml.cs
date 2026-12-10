using HyperAI.Core.Data.Datasets;
using HyperAI.Core.NeuralNetworks;
using HyperAI.Core.NeuralNetworks.Factory;
using HyperAI.Core.Trainings.Evaluators;
using HyperAI.Core.Trainings.Trainers;
using HyperAI.Visualizations;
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

public partial class MainWindow : Window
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
    private readonly TrainingConfigurationViewModel _trainingConfigurationViewModel;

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
        _trainingConfigurationViewModel = _viewModel.TrainingConfiguration;
        // ItemsSources must be set before DataContext so SelectedItem bindings can resolve.
        TrainingView.CmbOptimizerView.ItemsSource = new[] { "Adam", "SGD" };
        TrainingView.CmbLossView.ItemsSource = new[] { "CategoricalCrossEntropy", "BinaryCrossEntropy", "MeanSquaredError" };
        TrainingView.CmbRegularizationView.ItemsSource = new[] { "None", "L1", "L2" };
        TrainingView.CmbSchedulerView.ItemsSource = new[] { "None", "ExponentialDecay" };
        LogsView.CmbLogLevelView.ItemsSource = new[] { "Information", "Warning", "Error", "Debug", "Trace" };
        _logsViewModel.MinLogLevel = "Information";
        DataContext = _viewModel;

        NetworkView.GridLayersView.ItemsSource = Layers;
        HistoryView.GridHistoryView.ItemsSource = RunHistory;
        HistoryView.DataContext = _historyViewModel;
        DatasetView.DataContext = _datasetViewModel;
        NetworkView.DataContext = _networkViewModel;
        TrainingView.DataContext = _trainingConfigurationViewModel;
        AdvancedView.DataContext = _trainingConfigurationViewModel;
        LogsView.DataContext = _logsViewModel;
        LogsView.GridLogsView.ItemsSource = VisibleLogs;
        LogsView.ColumnsRequested = anchor => _gridColumnsEditor.ShowColumnsEditor(LogsView.GridLogsView, anchor, () => _gridColumnsEditor.Save(LogsView.GridLogsView, HistoryView.GridHistoryView));
        DashboardView.DataContext = _progressViewModel;
        ResultsView.DataContext = _resultsViewModel;
        _networkViewModel.NetworkSummaryChanged += summary => NetworkView.TxtNetworkSummaryView.Text = summary;
        _networkViewModel.Dialogs = _dialogs;
        _networkViewModel.GetDataset = () => _datasetViewModel.SelectedDataset;
        _networkViewModel.GetClassCount = () => _datasetViewModel.SpiralClasses;
        _networkViewModel.ConfigValidationRequested = UpdateConfigValidation;
        _networkViewModel.PresetApplied = (status, namedPreset) =>
        {
            if (namedPreset != null)
            {
                _trainingConfigurationViewModel.ApplyNamedPreset(namedPreset);
            }
            else if (status.StartsWith("Recommended preset applied for ", StringComparison.Ordinal) || status.StartsWith("Conv2D image preset applied for ", StringComparison.Ordinal))
            {
                ApplyDatasetDefaults(_datasetViewModel.SelectedDataset);
            }
            UpdateConfigValidation();
            SetStatus(status);
        };
        _trainingViewModel.StateChanged += OnRunStateChanged;
        _historyViewModel.LoadFromDisk();
        _gridColumnsEditor.Load(LogsView.GridLogsView, HistoryView.GridHistoryView);

        WireConfigViewModelEvents();

        LoadPreset("Spiral");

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
                try { ApplyDatasetDefaults(dataset); }
                finally { _datasetViewModel.SuppressPreview = false; }
                UpdateConfigValidation();
                TryAutoPreview();
                return;
            }
            if (e.PropertyName is nameof(DatasetViewModel.SpiralSamples) or nameof(DatasetViewModel.SpiralClasses)
                or nameof(DatasetViewModel.SpiralSeed) or nameof(DatasetViewModel.ValidationSplit) or nameof(DatasetViewModel.CustomPath))
            {
                if (_datasetViewModel.SuppressPreview) return;
                if (e.PropertyName is nameof(DatasetViewModel.SpiralSamples) or nameof(DatasetViewModel.SpiralClasses)
                    or nameof(DatasetViewModel.SpiralSeed)) TryAutoPreview();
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
        try { PreviewDataset_Click(this, new RoutedEventArgs()); }
        catch { /* best-effort preview */ }
    }










    private void ApplyDatasetDefaults(string dataset)
    {
        var defaults = _datasetViewModel.CreateDefaults(
            dataset,
            _datasetViewModel.SpiralClasses <= 0 ? (dataset == "Pinwheel" ? 5 : 2) : _datasetViewModel.SpiralClasses,
            _datasetViewModel.SpiralSamples);

        _datasetViewModel.DifficultyEnabled = defaults.DifficultyEnabled;
        _datasetViewModel.SeedEnabled = defaults.SeedEnabled;
        _datasetViewModel.ValidationSplitEnabled = defaults.ValidationSplitEnabled;
        _datasetViewModel.SamplesEnabled = defaults.SamplesEnabled;
        _datasetViewModel.ClassesEnabled = defaults.ClassesEnabled;

        _trainingConfigurationViewModel.Loss = defaults.Loss;
        _trainingConfigurationViewModel.BatchSize = defaults.BatchSize;
        _trainingConfigurationViewModel.Epochs = defaults.Epochs;
        _trainingConfigurationViewModel.LearningRate = defaults.LearningRate;
        if (defaults.SpiralClasses is int classes) _datasetViewModel.SpiralClasses = classes;
        if (defaults.SpiralSamples is int samples) _datasetViewModel.SpiralSamples = samples;
    }

    private void LoadPreset(string dataset)
    {
        int fallbackClasses = dataset == "Pinwheel" ? 5 : 3;
        var preset = _networkViewModel.ApplyDatasetPreset(dataset, _datasetViewModel.SpiralClasses <= 0 ? fallbackClasses : _datasetViewModel.SpiralClasses);

        if (preset.DatasetSelection != null) _datasetViewModel.SelectedDataset = preset.DatasetSelection;

        _trainingConfigurationViewModel.BatchSize = preset.BatchSize;
        _trainingConfigurationViewModel.Epochs = preset.Epochs;
        _trainingConfigurationViewModel.LearningRate = preset.LearningRate;
        _trainingConfigurationViewModel.Loss = preset.Loss;
        _trainingConfigurationViewModel.Optimizer = preset.Optimizer;
        _trainingConfigurationViewModel.EarlyStop = preset.EarlyStop;
        if (preset.EarlyStopPatience is int patience) _trainingConfigurationViewModel.EarlyStopPatience = patience;
        if (preset.EarlyStopMinDelta is float minDelta) _trainingConfigurationViewModel.EarlyStopMinDelta = minDelta;
    }

    private void ClearLogs()
    {
        _logsViewModel.ClearLogs();
        _progressViewModel.ClearProgressLines();
        LogsView.Refresh();
    }

    private void SetRunState(RunState state, string? status = null) => _trainingViewModel.SetState(state, status);

    private void SetStatus(string text)
    {
        _viewModel.StatusText = text;
        if (DashboardView?.LblStatusView != null)
            DashboardView.LblStatusView.Text = text;
    }

    private void OnRunStateChanged(RunState state, string? status)
    {
        _viewModel.RaiseCommandStatesChanged();
        SetStatus(status ?? state.ToString());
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

    private async Task RunAsync()
    {
        if (Layers.Count == 0)
        {
            _dialogs.ShowWarning("Add at least one layer.", "Network");
            return;
        }

        var ui = CaptureUiConfig();
        var issues = _trainingViewModel.Validate(ui);
        if (issues.Count > 0)
        {
            MainTabs.SelectedItem = TabLogs; LogsView.ChkLogWarnView.IsChecked = true;
            _viewModel.ConfigValidationText = "Config issues: " + string.Join(" | ", issues);
            _viewModel.ConfigValidationForeground = "#FF8C00";
            SetStatus("Fix configuration before training.");
            return;
        }
        _viewModel.ConfigValidationText = "Configuration OK. Starting...";
        _viewModel.ConfigValidationForeground = "#696969";

        ResultsView.TxtResultView.Clear();
        DashboardView.TxtProgressView.Clear();
        ClearLogs();
        ClearChartData();
        _progressViewModel.ResetRunMetrics();
        _resultsViewModel.StartRun(ui);
        _viewModel.RaiseCommandStatesChanged();
        _progressViewModel.LastPredictionDetails.Clear();
        _progressViewModel.PredictionSnapshots.Clear();
        DashboardView.SldPredictionSnapshotView.Minimum = 0;
        DashboardView.SldPredictionSnapshotView.Maximum = 0;
        DashboardView.SldPredictionSnapshotView.Value = 0;
        DashboardView.TxtSnapshotInfoView.Text = "0/0";
        _viewModel.RunSummaryText = "Run summary: running...";

        try
        {
            var progress = new Progress<ProgressInfo>(p => Dispatcher.BeginInvoke(() => ReportProgress(p)));
            var minLogLevel = Enum.TryParse<LogLevel>(_logsViewModel.MinLogLevel, out var lvl) ? lvl : LogLevel.Information;
            var result = await _trainingViewModel.RunTrainingAsync(ui, _logsViewModel.Sink, progress, minLogLevel);

            _resultsViewModel.SetResult(ui, result);
            _viewModel.RaiseCommandStatesChanged();
            _progressViewModel.SetLastPredictionDetails(result.Predictions);
            RenderPredictionPoints();

            var report = TrainingViewModel.BuildCompletedReport(ui, result, _progressViewModel.LastTrainLoss, _progressViewModel.LastValLoss, _progressViewModel.BestValLoss, _progressViewModel.BestValEpoch);
            ResultsView.TxtResultView.Text = report.ResultText;
            _viewModel.RunSummaryText = report.RunSummary;
            AddHistoryRow(ui, report.HistoryStatus, report.HistoryValLoss, report.HistoryAccuracy, report.HistoryNote);
            _viewModel.ConfigValidationText = report.ValidationMessage;
            _viewModel.ConfigValidationForeground = "#228B22";
            SetRunState(RunState.Completed, report.StatusMessage);
        }
        catch (OperationCanceledException)
        {
            var report = TrainingViewModel.BuildCancelledReport(_progressViewModel.LastTrainLoss, _progressViewModel.LastValLoss, _progressViewModel.BestValLoss, _progressViewModel.BestValEpoch);
            ResultsView.TxtResultView.Text = report.ResultText;
            _viewModel.RunSummaryText = report.RunSummary;
            AddHistoryRow(ui, report.HistoryStatus, report.HistoryValLoss, report.HistoryAccuracy, report.HistoryNote);
            _viewModel.ConfigValidationText = report.ValidationMessage;
            _viewModel.ConfigValidationForeground = "#FF8C00";
            SetRunState(RunState.Cancelled, report.StatusMessage);
        }
        catch (Exception ex)
        {
            var report = TrainingViewModel.BuildFailedReport(ex);
            ResultsView.TxtResultView.Text = report.ResultText;
            _viewModel.RunSummaryText = report.RunSummary;
            MainTabs.SelectedItem = TabLogs; LogsView.ChkLogWarnView.IsChecked = true;
            AddHistoryRow(ui, report.HistoryStatus, report.HistoryValLoss, report.HistoryAccuracy, report.HistoryNote);
            _viewModel.ConfigValidationText = report.ValidationMessage;
            _viewModel.ConfigValidationForeground = "#B22222";
            SetRunState(RunState.Failed, report.StatusMessage);
        }
        finally
        {
            _trainingViewModel.EndRun();
            _viewModel.RaiseCommandStatesChanged();
        }
    }

    private void ResetDefaults()
    {
        ResetDefaultsViewModel.Apply(
            _datasetViewModel,
            _trainingConfigurationViewModel,
            LoadPreset,
            ApplyDatasetDefaults,
            UpdateConfigValidation);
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

    private void ReportProgress(ProgressInfo p)
    {
        var update = _progressViewModel.ApplyProgress(p);

        DashboardView.PrgEpochView.Maximum = update.EpochMaximum;
        DashboardView.PrgEpochView.Value = update.EpochValue;
        DashboardView.PrgBatchView.Maximum = update.BatchMaximum;
        DashboardView.PrgBatchView.Value = update.BatchValue;
        SetStatus(update.StatusText);

        if (update.IsEpochCompleted)
        {
            if (update.RenderedProgressLines != null) DashboardView.TxtProgressView.Text = update.RenderedProgressLines;
            if (update.SnapshotAdded)
            {
                DashboardView.SldPredictionSnapshotView.Minimum = 0;
                DashboardView.SldPredictionSnapshotView.Maximum = update.SnapshotCount - 1;
                DashboardView.SldPredictionSnapshotView.Value = update.SnapshotIndex; // triggers render
                DashboardView.TxtSnapshotInfoView.Text = $"{update.SnapshotCount}/{update.SnapshotCount}";
            }
            if (update.RunSummary != null) TxtRunSummary.Text = update.RunSummary;
        }

        if (update.ShouldDraw) DrawChart();
    }

    private void FlushLogs() => LogsView.FlushFromSink();

    private void PreviewDataset_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var ui = CaptureUiConfig();
            var data = HyperAI_WPF.Services.DatasetFactory.Build(ui);
            if (!DatasetViewModel.CanRenderScatterPreview(data.TrainData))
            {
                DashboardView.TxtPreviewInfoView.Text = $"Dataset: {data.Name}. {data.Details}. Scatter preview is available for 2D feature datasets; image datasets are shown by training metrics/prediction counts.";
                ChartRenderer.DrawScatter(DashboardView.PlotDatasetPreviewView, "", new List<(double x, double y, int label)>(), showLegend: false);
                return;
            }
            var points = DatasetViewModel.BuildScatterPreview(data.TrainData, data.TrainLabels);
            ChartRenderer.DrawScatter(DashboardView.PlotDatasetPreviewView, "", points, showLegend: false);
            DashboardView.TxtPreviewInfoView.Text = $"Showing {points.Count} points from {data.Name}. {data.Details}";
        }
        catch (Exception ex)
        {
            DashboardView.TxtPreviewInfoView.Text = "Preview failed: " + ex.Message;
        }
    }

    private void RenderPredictionPoints() => DashboardView.RenderPredictionPoints();

    private void AddHistoryRow(UiRunConfig ui, string status, float valLoss, float accuracy, string note)
        => _historyViewModel.AddHistoryRow(ui, status, valLoss, accuracy, note);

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
            MainTabs.SelectedItem = TabLogs; LogsView.ChkLogWarnView.IsChecked = true;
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
            MainTabs.SelectedItem = TabLogs; LogsView.ChkLogWarnView.IsChecked = true;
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
            ApplyUiConfig(cfg);
            SetStatus("Config loaded.");
        }
        catch (Exception ex)
        {
            MainTabs.SelectedItem = TabLogs; LogsView.ChkLogWarnView.IsChecked = true;
            _dialogs.ShowError(ex.Message, "Load config failed");
        }
    }

    private void ApplyUiConfig(UiRunConfig cfg)
    {
        _trainingConfigurationViewModel.Apply(
            cfg,
            _datasetViewModel,
            layers => _networkViewModel.ReplaceAll(layers),
            ApplyDatasetDefaults);
        UpdateConfigValidation();
    }
}
