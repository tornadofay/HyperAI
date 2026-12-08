using HyperAI.Core.Data.Datasets;
using HyperAI.Core.NeuralNetworks;
using HyperAI.Core.NeuralNetworks.Factory;
using HyperAI.Core.Trainings.Evaluators;
using HyperAI.Core.Trainings.Trainers;
using HyperAI.Visualizations;
using HyperAI_WPF.Charts;
using HyperAI_WPF.Logging;
using HyperAI_WPF.Models;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Microsoft.Win32;
using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Threading;

namespace HyperAI_WPF;

public partial class MainWindow : Window
{
    private readonly UiLogSink _logSink = new();
    private readonly DispatcherTimer _logTimer;
    private CancellationTokenSource? _cts;

    public ObservableCollection<LayerRow> Layers { get; } = new();
    public ObservableCollection<LogRow> InfoLogs { get; } = new();
    public ObservableCollection<LogRow> DebugLogs { get; } = new();
    public ObservableCollection<LogRow> TraceLogs { get; } = new();
    public ObservableCollection<LogRow> ErrorLogs { get; } = new();
    public ObservableCollection<LogRow> VisibleLogs { get; } = new();
    public ObservableCollection<RunHistoryRow> RunHistory { get; } = new();

    private readonly List<(double x, double y)> _validationLossPoints = new();
    private readonly List<(double x, double y)> _batchLossPoints = new();
    private readonly List<(double x, double y, int label)> _predictionPoints = new();
    private readonly List<ScatterPoint> _lastPredictionDetails = new();
    private readonly List<PredictionSnapshot> _predictionSnapshots = new();
    private DateTime _lastChartDrawUtc = DateTime.MinValue;
    private RunResult? _lastResult;
    private UiRunConfig? _lastRunConfig;
    private bool _loadingHistory;
    private bool _suppressDatasetPreview;
    private int _batchStep = 0;
    private float _bestValLoss = float.PositiveInfinity;
    private int _bestValEpoch = 0;
    private float _lastTrainLoss = 0f;
    private float _lastValLoss = 0f;

    public MainWindow()
    {
        InitializeComponent();
        GridLayers.ItemsSource = Layers;
        GridHistory.ItemsSource = RunHistory;
        Layers.CollectionChanged += (_, _) => UpdateNetworkMap();
        RunHistory.CollectionChanged += (_, _) => SaveHistoryToDisk();
        LoadHistoryFromDisk();
        LoadUiSettings();

        CmbDataset.ItemsSource = new[] { "XOR", "Noisy XOR", "Spiral", "Circles", "Moons", "Gaussian Blobs", "Concentric Rings", "Checkerboard", "Pinwheel", "Tiny Stripes (8x8, Conv2D)", "Tiny Squares (8x8, Conv2D)", "Custom (CSV)" };
        CmbDifficulty.ItemsSource = new[] { "Easy", "Medium", "Hard" };
        CmbDifficulty.SelectedItem = "Medium";
        CmbOptimizer.ItemsSource = new[] { "Adam", "SGD" };
        CmbLoss.ItemsSource = new[] { "CategoricalCrossEntropy", "BinaryCrossEntropy", "MeanSquaredError" };
        CmbRegularization.ItemsSource = new[] { "None", "L1", "L2" };
        CmbScheduler.ItemsSource = new[] { "None", "ExponentialDecay" };
        CmbLogLevel.ItemsSource = new[] { "Information", "Warning", "Error", "Debug", "Trace" };
        CmbLogLevel.SelectedItem = "Information";
        CmbNetworkPreset.ItemsSource = new[]
        {
            "Recommended (Auto)",
            "MLP Small (fast)",
            "MLP Medium",
            "MLP Deep",
            "MLP Wide",
            "Tanh Deep",
            "BatchNorm + MLP",
            "Conv2D (image)"
        };
        CmbNetworkPreset.SelectedItem = "Recommended (Auto)";

        CmbOptimizer.SelectedItem = "Adam";
        CmbLoss.SelectedItem = "CategoricalCrossEntropy";
        CmbRegularization.SelectedItem = "None";
        CmbScheduler.SelectedItem = "None";
        CmbDataset.SelectedItem = "Spiral";

        LoadPreset("Spiral");
        UpdateOptimizerUi();
        UpdateRegularizationUi();
        UpdateSchedulerUi();

        _logTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(200) };
        _logTimer.Tick += (_, _) => FlushLogs();
        _logTimer.Start();
        Loaded += (_, _) => TryAutoPreview();
        Closed += (_, _) => { _logTimer.Stop(); _cts?.Cancel(); _cts?.Dispose(); };
    }

    private void Dataset_Changed(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
    {
        if (!IsLoaded) return;
        _suppressDatasetPreview = true;
        try { ApplyDatasetDefaults(CmbDataset.SelectedItem?.ToString() ?? "Spiral"); }
        finally { _suppressDatasetPreview = false; }
        UpdateConfigValidation();
        TryAutoPreview();
    }

    private void TryAutoPreview()
    {
        try { PreviewDataset_Click(this, new RoutedEventArgs()); }
        catch { /* best-effort preview */ }
    }

    private void CmbDataset_SelectionChanged(object sender, System.Windows.Controls.SelectionChangedEventArgs e) => Dataset_Changed(sender, e);

    private void Config_TextChanged(object sender, System.Windows.Controls.TextChangedEventArgs e)
    {
        if (!IsLoaded) return;
        UpdateConfigValidation();
    }

    private void DatasetParam_TextChanged(object sender, System.Windows.Controls.TextChangedEventArgs e)
    {
        if (!IsLoaded || _suppressDatasetPreview) return;
        UpdateConfigValidation();
        TryAutoPreview();
    }

    private void Config_CheckedChanged(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded) return;
        UpdateConfigValidation();
    }

    private void Optimizer_Changed(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
    {
        if (!IsLoaded) return;
        UpdateOptimizerUi();
        UpdateConfigValidation();
    }

    private void Regularization_Changed(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
    {
        if (!IsLoaded) return;
        UpdateRegularizationUi();
        UpdateConfigValidation();
    }

    private void Scheduler_Changed(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
    {
        if (!IsLoaded) return;
        UpdateSchedulerUi();
        UpdateConfigValidation();
    }

    private void ApplyRecommendedNetwork_Click(object sender, RoutedEventArgs e)
    {
        var dataset = CmbDataset.SelectedItem?.ToString() ?? "Spiral";
        LoadPreset(dataset);
        if (CmbDataset.SelectedItem?.ToString() != dataset) CmbDataset.SelectedItem = dataset;
        ApplyDatasetDefaults(dataset);
        UpdateConfigValidation();
        LblStatus.Text = $"Recommended network/settings applied for {dataset}.";
    }

    private void UpdateOptimizerUi()
    {
        bool adam = (CmbOptimizer.SelectedItem?.ToString() ?? "Adam") == "Adam";
        if (TxtAdamBeta1 != null) TxtAdamBeta1.IsEnabled = adam;
        if (TxtAdamBeta2 != null) TxtAdamBeta2.IsEnabled = adam;
    }

    private void UpdateRegularizationUi()
    {
        bool on = (CmbRegularization.SelectedItem?.ToString() ?? "None") != "None";
        if (TxtRegularizationLambda != null) TxtRegularizationLambda.IsEnabled = on;
    }

    private void UpdateSchedulerUi()
    {
        bool on = (CmbScheduler.SelectedItem?.ToString() ?? "None") != "None";
        if (TxtSchedulerDecayRate != null) TxtSchedulerDecayRate.IsEnabled = on;
        if (TxtSchedulerDecaySteps != null) TxtSchedulerDecaySteps.IsEnabled = on;
    }

    private void ApplyDatasetDefaults(string dataset)
    {
        if (CmbDifficulty != null)
            CmbDifficulty.IsEnabled = dataset is not "XOR" and not "Custom (CSV)";
        if (TxtSeed != null) TxtSeed.IsEnabled = dataset is "Spiral" or "Circles" or "Moons" or "Gaussian Blobs" or "Noisy XOR" or "Concentric Rings" or "Checkerboard" or "Pinwheel";
        if (TxtValidationSplit != null) TxtValidationSplit.IsEnabled = dataset == "Custom (CSV)";
        if (TxtSpiralSamples != null) TxtSpiralSamples.IsEnabled = dataset != "XOR" && dataset != "Custom (CSV)";
        if (TxtSpiralClasses != null) TxtSpiralClasses.IsEnabled = dataset is "Spiral" or "Gaussian Blobs" or "Concentric Rings" or "Pinwheel";
        switch (dataset)
        {
            case "XOR":
                CmbLoss.SelectedItem = "BinaryCrossEntropy";
                TxtBatchSize.Text = "4";
                TxtEpochs.Text = "150";
                TxtLearningRate.Text = "0.01";
                TxtSpiralClasses.Text = "2";
                TxtSpiralClasses.IsReadOnly = true;
                break;
            case "Noisy XOR":
                CmbLoss.SelectedItem = "BinaryCrossEntropy";
                TxtBatchSize.Text = "32";
                TxtEpochs.Text = "300";
                TxtLearningRate.Text = "0.01";
                TxtSpiralClasses.Text = "2";
                TxtSpiralClasses.IsReadOnly = true;
                if (string.IsNullOrWhiteSpace(TxtSpiralSamples.Text)) TxtSpiralSamples.Text = "200";
                break;
            case "Spiral":
                CmbLoss.SelectedItem = "CategoricalCrossEntropy";
                TxtBatchSize.Text = "3000";
                TxtEpochs.Text = "200";
                TxtLearningRate.Text = "0.01";
                if (string.IsNullOrWhiteSpace(TxtSpiralClasses.Text) || TxtSpiralClasses.Text == "2") TxtSpiralClasses.Text = "3";
                TxtSpiralClasses.IsReadOnly = false;
                break;
            case "Circles":
            case "Moons":
                CmbLoss.SelectedItem = "CategoricalCrossEntropy";
                TxtBatchSize.Text = "128";
                TxtEpochs.Text = "200";
                TxtLearningRate.Text = "0.01";
                TxtSpiralClasses.Text = "2";
                TxtSpiralClasses.IsReadOnly = true;
                break;
            case "Gaussian Blobs":
                CmbLoss.SelectedItem = "CategoricalCrossEntropy";
                TxtBatchSize.Text = "128";
                TxtEpochs.Text = "150";
                TxtLearningRate.Text = "0.01";
                if (string.IsNullOrWhiteSpace(TxtSpiralClasses.Text) || TxtSpiralClasses.Text == "2") TxtSpiralClasses.Text = "3";
                TxtSpiralClasses.IsReadOnly = false;
                break;
            case "Concentric Rings":
                CmbLoss.SelectedItem = "CategoricalCrossEntropy";
                TxtBatchSize.Text = "128";
                TxtEpochs.Text = "250";
                TxtLearningRate.Text = "0.01";
                if (string.IsNullOrWhiteSpace(TxtSpiralClasses.Text) || TxtSpiralClasses.Text == "2") TxtSpiralClasses.Text = "3";
                TxtSpiralClasses.IsReadOnly = false;
                break;
            case "Checkerboard":
                CmbLoss.SelectedItem = "CategoricalCrossEntropy";
                TxtBatchSize.Text = "128";
                TxtEpochs.Text = "300";
                TxtLearningRate.Text = "0.01";
                TxtSpiralClasses.Text = "2";
                TxtSpiralClasses.IsReadOnly = true;
                break;
            case "Pinwheel":
                CmbLoss.SelectedItem = "CategoricalCrossEntropy";
                TxtBatchSize.Text = "128";
                TxtEpochs.Text = "300";
                TxtLearningRate.Text = "0.01";
                if (string.IsNullOrWhiteSpace(TxtSpiralClasses.Text) || int.TryParse(TxtSpiralClasses.Text, out var pc) && pc < 3) TxtSpiralClasses.Text = "5";
                TxtSpiralClasses.IsReadOnly = false;
                break;
            case "Tiny Stripes (8x8, Conv2D)":
            case "Tiny Squares (8x8, Conv2D)":
                CmbLoss.SelectedItem = "CategoricalCrossEntropy";
                TxtBatchSize.Text = "32";
                TxtEpochs.Text = "30";
                TxtLearningRate.Text = "0.01";
                TxtSpiralSamples.Text = "200";
                TxtSpiralClasses.Text = "2";
                TxtSpiralClasses.IsReadOnly = true;
                break;
            default:
                CmbLoss.SelectedItem = "CategoricalCrossEntropy";
                TxtBatchSize.Text = "64";
                TxtEpochs.Text = "100";
                TxtLearningRate.Text = "0.01";
                TxtSpiralClasses.IsReadOnly = false;
                break;
        }
    }

    private void Browse_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "CSV files (*.csv)|*.csv|All files (*.*)|*.*" };
        if (dlg.ShowDialog(this) == true)
            TxtCustomPath.Text = dlg.FileName;
    }

    private void ApplyPreset_Click(object sender, RoutedEventArgs e) => LoadPreset(CmbDataset.SelectedItem?.ToString() ?? "Spiral");
    private void ResetPreset_Click(object sender, RoutedEventArgs e) => LoadPreset(CmbDataset.SelectedItem?.ToString() ?? "Spiral");

    private void NetworkPreset_Changed(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
    {
        if (!IsLoaded) return;
        var preset = CmbNetworkPreset?.SelectedItem?.ToString() ?? "Recommended (Auto)";
        if (TxtPresetHint != null)
            TxtPresetHint.Text = preset switch
            {
                "Recommended (Auto)" => "Uses the recommended network and training defaults for the selected dataset.",
                "MLP Small (fast)" => "Small 2-layer MLP. Fast, good for quick experiments.",
                "MLP Medium" => "Balanced 3-layer MLP for most 2D datasets.",
                "MLP Deep" => "Deeper MLP for harder boundaries (spiral/pinwheel/checkerboard).",
                "MLP Wide" => "Wider MLP (more neurons) with fewer layers.",
                "Tanh Deep" => "Tanh-based MLP, often good for XOR/noisy XOR and smooth boundaries.",
                "BatchNorm + MLP" => "MLP with BatchNorm for more stable/deeper training.",
                "Conv2D (image)" => "Conv2D + Flatten + Dense for image datasets (Tiny Stripes/Squares).",
                _ => "Preset auto-adjusts to dataset input/output/classes."
            };
    }

    private void ApplyNetworkPreset_Click(object sender, RoutedEventArgs e)
    {
        var dataset = CmbDataset.SelectedItem?.ToString() ?? "Spiral";
        var preset = CmbNetworkPreset?.SelectedItem?.ToString() ?? "Recommended (Auto)";
        bool isImage = dataset.Contains("8x8", StringComparison.OrdinalIgnoreCase) && dataset.Contains("Conv2D", StringComparison.OrdinalIgnoreCase);

        if (preset == "Recommended (Auto)")
        {
            LoadPreset(dataset);
            ApplyDatasetDefaults(dataset);
            UpdateConfigValidation();
            LblStatus.Text = $"Recommended preset applied for {dataset}.";
            return;
        }

        if (preset == "Conv2D (image)")
        {
            if (!isImage)
            {
                MessageBox.Show(this, "Conv2D (image) preset is for image datasets (Tiny Stripes / Tiny Squares). Select an image dataset first.", "Preset", MessageBoxButton.OK, MessageBoxImage.Information);
                return;
            }
            LoadPreset(dataset); // image presets already defined
            ApplyDatasetDefaults(dataset);
            UpdateConfigValidation();
            LblStatus.Text = $"Conv2D image preset applied for {dataset}.";
            return;
        }

        if (isImage)
        {
            MessageBox.Show(this, "This is an image dataset. Use the 'Conv2D (image)' or 'Recommended (Auto)' preset.", "Preset", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        int input = 2;
        int classCount = Math.Max(2, int.TryParse(TxtSpiralClasses.Text, out var c) ? c : 3);
        int output = dataset switch { "XOR" or "Noisy XOR" => 1, "Spiral" => classCount, "Circles" or "Moons" or "Checkerboard" => 2, "Gaussian Blobs" or "Concentric Rings" or "Pinwheel" => classCount, _ => classCount };
        string outAct = dataset is "XOR" or "Noisy XOR" ? "Sigmoid" : "Identity";
        bool binary = dataset is "XOR" or "Noisy XOR";
        string hidden = preset == "Tanh Deep" ? "Tanh" : (dataset == "Checkerboard" ? "Tanh" : "Relu");
        string init = hidden == "Tanh" ? "Xavier" : "He";

        Layers.Clear();
        switch (preset)
        {
            case "MLP Small (fast)":
                Layers.Add(new LayerRow("Dense", input, 16, hidden, init));
                Layers.Add(new LayerRow("Dense", 16, output, outAct, init));
                TxtEpochs.Text = "120"; TxtBatchSize.Text = "64"; TxtLearningRate.Text = "0.01";
                break;
            case "MLP Deep":
                Layers.Add(new LayerRow("Dense", input, 64, hidden, init));
                Layers.Add(new LayerRow("Dense", 64, 64, hidden, init));
                Layers.Add(new LayerRow("Dense", 64, 64, hidden, init));
                Layers.Add(new LayerRow("Dense", 64, output, outAct, init));
                TxtEpochs.Text = "350"; TxtBatchSize.Text = "128"; TxtLearningRate.Text = "0.01";
                break;
            case "MLP Wide":
                Layers.Add(new LayerRow("Dense", input, 128, hidden, init));
                Layers.Add(new LayerRow("Dense", 128, 64, hidden, init));
                Layers.Add(new LayerRow("Dense", 64, output, outAct, init));
                TxtEpochs.Text = "250"; TxtBatchSize.Text = "128"; TxtLearningRate.Text = "0.005";
                break;
            case "Tanh Deep":
                Layers.Add(new LayerRow("Dense", input, 32, "Tanh", "Xavier"));
                Layers.Add(new LayerRow("Dense", 32, 32, "Tanh", "Xavier"));
                Layers.Add(new LayerRow("Dense", 32, 16, "Tanh", "Xavier"));
                Layers.Add(new LayerRow("Dense", 16, output, outAct, "Xavier"));
                TxtEpochs.Text = "400"; TxtBatchSize.Text = binary ? "16" : "64"; TxtLearningRate.Text = "0.01";
                break;
            case "BatchNorm + MLP":
                Layers.Add(new LayerRow("Dense", input, 64, "Relu", "He"));
                Layers.Add(new LayerRow("BatchNorm", 64, 64, "None", "He", 0.2f, 0.9f, 0.00001f));
                Layers.Add(new LayerRow("Dense", 64, 64, "Relu", "He"));
                Layers.Add(new LayerRow("BatchNorm", 64, 64, "None", "He", 0.2f, 0.9f, 0.00001f));
                Layers.Add(new LayerRow("Dense", 64, output, outAct, "He"));
                TxtEpochs.Text = "300"; TxtBatchSize.Text = "128"; TxtLearningRate.Text = "0.01";
                break;
            default: // MLP Medium
                Layers.Add(new LayerRow("Dense", input, 64, hidden, init));
                Layers.Add(new LayerRow("Dense", 64, 64, hidden, init));
                Layers.Add(new LayerRow("Dense", 64, output, outAct, init));
                TxtEpochs.Text = "250"; TxtBatchSize.Text = "128"; TxtLearningRate.Text = "0.01";
                break;
        }

        CmbLoss.SelectedItem = binary ? "BinaryCrossEntropy" : "CategoricalCrossEntropy";
        CmbOptimizer.SelectedItem = "Adam";
        ChkEarlyStopping.IsChecked = true;
        TxtEarlyStopPatience.Text = "20";
        TxtEarlyStopMinDelta.Text = "0.0001";
        SyncLayerSizes(0);
        UpdateNetworkMap();
        UpdateConfigValidation();
        LblStatus.Text = $"Preset '{preset}' applied for {dataset}.";
    }

    private void LoadPreset(string dataset)
    {
        Layers.Clear();
        switch (dataset)
        {
            case "XOR":
                CmbDataset.SelectedItem = "XOR";
                Layers.Add(new LayerRow("Dense", 2, 8, "Tanh", "Xavier"));
                Layers.Add(new LayerRow("Dense", 8, 1, "Sigmoid", "Xavier"));
                TxtBatchSize.Text = "4"; TxtEpochs.Text = "300"; TxtLearningRate.Text = "0.05";
                CmbLoss.SelectedItem = "BinaryCrossEntropy"; CmbOptimizer.SelectedItem = "Adam";
                ChkEarlyStopping.IsChecked = false;
                break;
            case "Spiral":
                CmbDataset.SelectedItem = "Spiral";
                int spiralClasses = Math.Max(2, int.TryParse(TxtSpiralClasses.Text, out var sc) ? sc : 3);
                Layers.Add(new LayerRow("Dense", 2, 64, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 64, 64, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 64, 64, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 64, spiralClasses, "Identity", "He"));
                TxtBatchSize.Text = "256"; TxtEpochs.Text = "300"; TxtLearningRate.Text = "0.01";
                CmbLoss.SelectedItem = "CategoricalCrossEntropy"; CmbOptimizer.SelectedItem = "Adam";
                ChkEarlyStopping.IsChecked = true; TxtEarlyStopPatience.Text = "20"; TxtEarlyStopMinDelta.Text = "0.0001";
                break;
            case "Circles":
                CmbDataset.SelectedItem = "Circles";
                Layers.Add(new LayerRow("Dense", 2, 32, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 32, 32, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 32, 16, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 16, 2, "Identity", "He"));
                TxtBatchSize.Text = "64"; TxtEpochs.Text = "300"; TxtLearningRate.Text = "0.01";
                CmbLoss.SelectedItem = "CategoricalCrossEntropy"; CmbOptimizer.SelectedItem = "Adam";
                ChkEarlyStopping.IsChecked = true; TxtEarlyStopPatience.Text = "20"; TxtEarlyStopMinDelta.Text = "0.0001";
                break;
            case "Moons":
                CmbDataset.SelectedItem = "Moons";
                Layers.Add(new LayerRow("Dense", 2, 32, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 32, 32, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 32, 16, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 16, 2, "Identity", "He"));
                TxtBatchSize.Text = "64"; TxtEpochs.Text = "300"; TxtLearningRate.Text = "0.01";
                CmbLoss.SelectedItem = "CategoricalCrossEntropy"; CmbOptimizer.SelectedItem = "Adam";
                ChkEarlyStopping.IsChecked = true; TxtEarlyStopPatience.Text = "20"; TxtEarlyStopMinDelta.Text = "0.0001";
                break;
            case "Gaussian Blobs":
                CmbDataset.SelectedItem = "Gaussian Blobs";
                Layers.Add(new LayerRow("Dense", 2, 16, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 16, 16, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 16, Math.Max(2, int.TryParse(TxtSpiralClasses.Text, out var bc) ? bc : 3), "Identity", "He"));
                TxtBatchSize.Text = "64"; TxtEpochs.Text = "200"; TxtLearningRate.Text = "0.01";
                CmbLoss.SelectedItem = "CategoricalCrossEntropy"; CmbOptimizer.SelectedItem = "Adam";
                ChkEarlyStopping.IsChecked = true; TxtEarlyStopPatience.Text = "15"; TxtEarlyStopMinDelta.Text = "0.0001";
                break;
            case "Noisy XOR":
                CmbDataset.SelectedItem = "Noisy XOR";
                Layers.Add(new LayerRow("Dense", 2, 16, "Tanh", "Xavier"));
                Layers.Add(new LayerRow("Dense", 16, 16, "Tanh", "Xavier"));
                Layers.Add(new LayerRow("Dense", 16, 1, "Sigmoid", "Xavier"));
                TxtBatchSize.Text = "32"; TxtEpochs.Text = "400"; TxtLearningRate.Text = "0.01";
                CmbLoss.SelectedItem = "BinaryCrossEntropy"; CmbOptimizer.SelectedItem = "Adam";
                ChkEarlyStopping.IsChecked = true; TxtEarlyStopPatience.Text = "30"; TxtEarlyStopMinDelta.Text = "0.0001";
                break;
            case "Concentric Rings":
                CmbDataset.SelectedItem = "Concentric Rings";
                {
                    int rc = Math.Max(2, int.TryParse(TxtSpiralClasses.Text, out var rcv) ? rcv : 3);
                    Layers.Add(new LayerRow("Dense", 2, 32, "Relu", "He"));
                    Layers.Add(new LayerRow("Dense", 32, 32, "Relu", "He"));
                    Layers.Add(new LayerRow("Dense", 32, rc, "Identity", "He"));
                }
                TxtBatchSize.Text = "128"; TxtEpochs.Text = "300"; TxtLearningRate.Text = "0.01";
                CmbLoss.SelectedItem = "CategoricalCrossEntropy"; CmbOptimizer.SelectedItem = "Adam";
                ChkEarlyStopping.IsChecked = true; TxtEarlyStopPatience.Text = "20"; TxtEarlyStopMinDelta.Text = "0.0001";
                break;
            case "Checkerboard":
                CmbDataset.SelectedItem = "Checkerboard";
                Layers.Add(new LayerRow("Dense", 2, 64, "Tanh", "Xavier"));
                Layers.Add(new LayerRow("Dense", 64, 64, "Tanh", "Xavier"));
                Layers.Add(new LayerRow("Dense", 64, 32, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 32, 2, "Identity", "He"));
                TxtBatchSize.Text = "128"; TxtEpochs.Text = "400"; TxtLearningRate.Text = "0.005";
                CmbLoss.SelectedItem = "CategoricalCrossEntropy"; CmbOptimizer.SelectedItem = "Adam";
                ChkEarlyStopping.IsChecked = true; TxtEarlyStopPatience.Text = "30"; TxtEarlyStopMinDelta.Text = "0.0001";
                break;
            case "Pinwheel":
                CmbDataset.SelectedItem = "Pinwheel";
                {
                    int pc = Math.Max(3, int.TryParse(TxtSpiralClasses.Text, out var pcv) ? pcv : 5);
                    Layers.Add(new LayerRow("Dense", 2, 64, "Relu", "He"));
                    Layers.Add(new LayerRow("Dense", 64, 64, "Relu", "He"));
                    Layers.Add(new LayerRow("Dense", 64, 64, "Relu", "He"));
                    Layers.Add(new LayerRow("Dense", 64, pc, "Identity", "He"));
                }
                TxtBatchSize.Text = "128"; TxtEpochs.Text = "400"; TxtLearningRate.Text = "0.01";
                CmbLoss.SelectedItem = "CategoricalCrossEntropy"; CmbOptimizer.SelectedItem = "Adam";
                ChkEarlyStopping.IsChecked = true; TxtEarlyStopPatience.Text = "25"; TxtEarlyStopMinDelta.Text = "0.0001";
                break;
            case "Tiny Stripes (8x8, Conv2D)":
            case "Tiny Squares (8x8, Conv2D)":
                // dataset selection handled by caller
                {
                    var conv1 = new LayerRow("Conv2D", 1, 8, "Relu", "He") { KernelSize = 3, Stride = 1, Padding = 1 };
                    var conv2 = new LayerRow("Conv2D", 8, 16, "Relu", "He") { KernelSize = 3, Stride = 1, Padding = 1 };
                    Layers.Add(conv1);
                    Layers.Add(conv2);
                    Layers.Add(new LayerRow("Flatten", 0, 0, "None", "He"));
                    Layers.Add(new LayerRow("Dense", 16 * 8 * 8, 32, "Relu", "He"));
                    Layers.Add(new LayerRow("Dense", 32, 2, "Identity", "He"));
                }
                TxtBatchSize.Text = "32"; TxtEpochs.Text = "25"; TxtLearningRate.Text = "0.01";
                CmbLoss.SelectedItem = "CategoricalCrossEntropy"; CmbOptimizer.SelectedItem = "Adam";
                ChkEarlyStopping.IsChecked = true; TxtEarlyStopPatience.Text = "5"; TxtEarlyStopMinDelta.Text = "0.001";
                break;
            default:
                CmbDataset.SelectedItem = "Custom (CSV)";
                Layers.Add(new LayerRow("Dense", 2, 32, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 32, 16, "Relu", "He"));
                Layers.Add(new LayerRow("Dense", 16, 2, "Identity", "He"));
                TxtBatchSize.Text = "64"; TxtEpochs.Text = "200"; TxtLearningRate.Text = "0.01";
                CmbLoss.SelectedItem = "CategoricalCrossEntropy"; CmbOptimizer.SelectedItem = "Adam";
                ChkEarlyStopping.IsChecked = true; TxtEarlyStopPatience.Text = "15"; TxtEarlyStopMinDelta.Text = "0.0001";
                break;
        }
        SyncLayerSizes(0);
        UpdateNetworkMap();
    }

    private static LayerRow CopyLayerRow(LayerRow src, int? inputSize = null, int? outputSize = null)
    {
        return new LayerRow(src.Type, inputSize ?? src.InputSize, outputSize ?? src.OutputSize, src.Activation, src.Initializer, src.DropoutRate, src.Momentum, src.Epsilon)
        {
            KernelSize = src.KernelSize,
            Stride = src.Stride,
            Padding = src.Padding
        };
    }
    private void SyncLayerSizes(int changedIndex)
    {
        if (changedIndex < 0 || changedIndex >= Layers.Count) return;
        bool hasConv = Layers.Any(l => l.Type == "Conv2D" || l.Type == "Flatten");

        // Forward pass: propagate output size to next layer input/features.
        for (int i = 0; i < Layers.Count - 1; i++)
        {
            int curOut = GetEffectiveOutputSize(i);
            var next = Layers[i + 1];

            if (next.Type == "Dense" && curOut > 0 && next.InputSize != curOut)
            {
                // Don't overwrite manually-set Dense input after Flatten/Conv2D (shape depends on spatial dims).
                if (hasConv && (Layers[i].Type == "Flatten" || Layers[i].Type == "Conv2D")) continue;
                Layers[i + 1] = CopyLayerRow(next, inputSize: curOut);
            }
            else if (next.Type == "BatchNorm" && curOut > 0 && next.OutputSize != curOut)
                Layers[i + 1] = CopyLayerRow(next, outputSize: curOut);
            else if (next.Type == "Dropout" && curOut > 0 && next.OutputSize != curOut)
                Layers[i + 1] = CopyLayerRow(next, outputSize: curOut);
        }

        // Backward pass from changed layer: if user edited a Dense input, adjust previous Dense/BatchNorm output.
        var changed = Layers[changedIndex];
        if (changed.Type == "Dense" && changedIndex > 0)
        {
            var prev = Layers[changedIndex - 1];
            if (prev.Type == "Dense" && prev.OutputSize != changed.InputSize)
                Layers[changedIndex - 1] = CopyLayerRow(prev, outputSize: changed.InputSize);
            else if (prev.Type == "BatchNorm" && prev.OutputSize != changed.InputSize)
                Layers[changedIndex - 1] = CopyLayerRow(prev, outputSize: changed.InputSize);
        }
    }

    private int GetEffectiveOutputSize(int index)
    {
        for (int i = index; i >= 0; i--)
        {
            var l = Layers[i];
            if (l.Type == "Dense" || l.Type == "BatchNorm") return l.OutputSize;
            // Dropout passes through; keep looking back.
        }
        return Layers[index].OutputSize;
    }

    private static int GetLayerOutputSize(LayerRow layer) => layer.Type switch
    {
        "Dense" => layer.OutputSize,
        "BatchNorm" => layer.OutputSize,
        _ => layer.OutputSize
    };

    private void UpdateNetworkMap()
    {
        if (Layers.Count == 0)
        {
            TxtNetworkSummary.Text = "Model map: add layers to see the flow.";
            return;
        }

        var parts = new List<string>();
        parts.Add($"Input({Layers[0].InputSize})");
        foreach (var l in Layers)
        {
            parts.Add(l.Type switch
            {
                "BatchNorm" => $"BatchNorm({l.OutputSize}, m={l.Momentum:0.##})",
                "Dropout" => $"Dropout({l.DropoutRate:0.##})",
                _ => $"Dense({l.InputSize}->{l.OutputSize}, {l.Activation})"
            });
        }
        parts.Add("Loss");
        TxtNetworkSummary.Text = "Model map: " + string.Join("  ->  ", parts);
    }

    private void AddLayer_Click(object sender, RoutedEventArgs e)
    {
        int suggested = Layers.Count > 0 ? GetLayerOutputSize(Layers[^1]) : 2;
        var template = new LayerRow("Dense", Math.Max(1, suggested), Math.Max(1, suggested), "Relu", "He");
        var dlg = new LayerEditorDialog(template, suggested) { Owner = this, Title = "Add Layer" };
        if (dlg.ShowDialog() != true || dlg.Result == null) return;

        var row = dlg.Result;
        if (row.Type == "Dense" && Layers.Count > 0)
        {
            var prev = Layers[^1];
            row.InputSize = GetLayerOutputSize(prev);
        }
        Layers.Add(row);
        SyncLayerSizes(Layers.Count - 1);
        GridLayers.SelectedIndex = Layers.Count - 1;
    }

    private void EditLayer_Click(object sender, RoutedEventArgs e)
    {
        int i = GridLayers.SelectedIndex;
        if (i < 0 || i >= Layers.Count)
        {
            MessageBox.Show(this, "Select a layer to edit.", "Network", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        var suggested = i > 0 ? GetLayerOutputSize(Layers[i - 1]) : Layers[i].InputSize;
        var dlg = new LayerEditorDialog(CloneLayer(Layers[i]), suggested) { Owner = this, Title = "Edit Layer" };
        if (dlg.ShowDialog() != true || dlg.Result == null) return;

        Layers[i] = dlg.Result;
        SyncLayerSizes(i);
        GridLayers.SelectedIndex = i;
    }

    private void GridLayers_MouseDoubleClick(object sender, System.Windows.Input.MouseButtonEventArgs e)
    {
        if (GridLayers.SelectedItem is LayerRow) EditLayer_Click(sender, e);
    }

    private static LayerRow CloneLayer(LayerRow row)
    {
        return new LayerRow(row.Type, row.InputSize, row.OutputSize, row.Activation, row.Initializer)
        {
            DropoutRate = row.DropoutRate,
            Momentum = row.Momentum,
            Epsilon = row.Epsilon,
            KernelSize = row.KernelSize,
            Stride = row.Stride,
            Padding = row.Padding
        };
    }

    private void RemoveLayer_Click(object sender, RoutedEventArgs e)
    {
        if (GridLayers.SelectedIndex >= 0)
        {
            int idx = GridLayers.SelectedIndex;
            Layers.RemoveAt(idx);
            SyncLayerSizes(Math.Max(0, idx - 1));
        }
    }

    private void MoveUp_Click(object sender, RoutedEventArgs e) => MoveLayer(-1);
    private void MoveDown_Click(object sender, RoutedEventArgs e) => MoveLayer(1);

    private void MoveLayer(int dir)
    {
        int idx = GridLayers.SelectedIndex;
        int newIdx = idx + dir;
        if (idx < 0 || newIdx < 0 || newIdx >= Layers.Count) return;
        var item = Layers[idx];
        Layers.RemoveAt(idx);
        Layers.Insert(newIdx, item);
        SyncLayerSizes(newIdx);
        GridLayers.SelectedIndex = newIdx;
    }

    private void ClearLogs_Click(object sender, RoutedEventArgs e)
    {
        _logSink.Clear();
        InfoLogs.Clear(); DebugLogs.Clear(); TraceLogs.Clear(); ErrorLogs.Clear(); VisibleLogs.Clear(); TxtProgress.Clear();
    }

    private RunState _runState = RunState.Idle;

    private void SetRunState(RunState state, string? status = null)
    {
        _runState = state;
        BtnRun.IsEnabled = state != RunState.Running && state != RunState.Cancelling;
        BtnStop.IsEnabled = state == RunState.Running;
        LblStatus.Text = status ?? state.ToString();
    }

    private void Stop_Click(object sender, RoutedEventArgs e)
    {
        if (_runState != RunState.Running) return;
        SetRunState(RunState.Cancelling, "Cancelling...");
        _cts?.Cancel();
    }

    private void LogFilterText_TextChanged(object sender, System.Windows.Controls.TextChangedEventArgs e)
    {
        if (!IsLoaded) return;
        RefreshVisibleLogs();
    }

    private void LogFilter_TextChanged(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded) return;
        RefreshVisibleLogs();
    }

    // (legacy) column visibility handler no longer used; kept for safety if referenced by old XAML.
    private void ColumnVisibility_Checked(object sender, RoutedEventArgs e) { }

    private void ChartOption_Changed(object sender, RoutedEventArgs e) => DrawChart();

    private void ClearChart_Click(object sender, RoutedEventArgs e)
    {
        ClearChartData();
        DrawChart();
    }

    private void ClearChartData()
    {
        _validationLossPoints.Clear();
        _batchLossPoints.Clear();
        _predictionPoints.Clear();
        _predictionSnapshots.Clear();
        _lastPredictionDetails.Clear();
        _batchStep = 0;
        if (SldPredictionSnapshot != null)
        {
            SldPredictionSnapshot.Minimum = 0;
            SldPredictionSnapshot.Maximum = 0;
            SldPredictionSnapshot.Value = 0;
        }
        if (TxtSnapshotInfo != null) TxtSnapshotInfo.Text = "0/0";
        DrawPredictionChart();
    }

    private void DrawChart()
    {
        ChartRenderer.DrawLine(PlotValidation, "Validation loss (per epoch)", _validationLossPoints, "#1E90FF", true, 0.0, "");
        ChartRenderer.DrawLine(PlotBatch, "Batch loss (per batch)", _batchLossPoints, "#FF4500", true, 0.0, "");

        var smoothed = ChartRenderer.BuildMovingAverage(_batchLossPoints, 10);
        ChartRenderer.DrawLine(PlotSmoothed, "Smoothed batch loss (moving average)", smoothed, "#3CB371", true, 0.0, "");

        var delta = ChartRenderer.BuildDelta(_validationLossPoints);
        ChartRenderer.DrawLine(PlotDelta, "Validation loss change (delta per epoch)", delta, "#9370DB", true, 0.0, "No change");
        DrawPredictionChart();
    }

    private void DrawPredictionChart()
    {
        if (_predictionPoints.Count == 0)
        {
            ChartRenderer.DrawScatter(PlotPredictions, "", new List<(double x, double y, int label)>(), showLegend: false);
            return;
        }
        ChartRenderer.DrawScatter(PlotPredictions, "", _predictionPoints, showLegend: false);
    }

    private static void ApplyLogFilter(System.Windows.Controls.DataGrid grid, ObservableCollection<LogRow> source, string? filter)
    {
        if (string.IsNullOrWhiteSpace(filter))
        {
            grid.ItemsSource = source;
            return;
        }
        var f = filter.Trim();
        grid.ItemsSource = source.Where(r => (r.Message?.Contains(f, StringComparison.OrdinalIgnoreCase) ?? false)
            || (r.Category?.Contains(f, StringComparison.OrdinalIgnoreCase) ?? false)
            || (r.Scopes?.Contains(f, StringComparison.OrdinalIgnoreCase) ?? false)
            || (r.Level?.Contains(f, StringComparison.OrdinalIgnoreCase) ?? false)).ToList();
    }
    private async void Run_Click(object sender, RoutedEventArgs e)
    {
        if (Layers.Count == 0)
        {
            MessageBox.Show(this, "Add at least one layer.", "Network", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var ui = CaptureUiConfig();
        var issues = ValidateConfig(ui);
        if (issues.Count > 0)
        {
            MainTabs.SelectedItem = TabLogs; ChkLogWarn.IsChecked = true;
            TxtConfigValidation.Text = "⚠ " + string.Join(" | ", issues);
            TxtConfigValidation.Foreground = System.Windows.Media.Brushes.DarkOrange;
            LblStatus.Text = "Fix configuration before training.";
            return;
        }
        TxtConfigValidation.Text = "Configuration OK. Starting...";
        TxtConfigValidation.Foreground = System.Windows.Media.Brushes.DimGray;

        TxtResult.Clear();
        TxtProgress.Clear();
        ClearLogBuffers();
        ClearChartData();
        _bestValLoss = float.PositiveInfinity; _bestValEpoch = 0; _lastTrainLoss = 0; _lastValLoss = 0;
        _lastResult = null;
        _lastPredictionDetails.Clear();
        _predictionSnapshots.Clear();
        SldPredictionSnapshot.Minimum = 0;
        SldPredictionSnapshot.Maximum = 0;
        SldPredictionSnapshot.Value = 0;
        TxtSnapshotInfo.Text = "0/0";
        _lastRunConfig = ui;
        TxtRunSummary.Text = "Run summary: running...";
        _cts = new CancellationTokenSource();
        SetRunState(RunState.Running, "Running...");

        try
        {
            var runner = new HyperAI_WPF.Services.TrainingRunner();
            var progress = new Progress<ProgressInfo>(p => Dispatcher.BeginInvoke(() => ReportProgress(p)));
            var minLogLevel = Enum.TryParse<LogLevel>(CmbLogLevel?.SelectedItem?.ToString(), out var lvl) ? lvl : LogLevel.Information;
            var result = await Task.Run(() => runner.RunAsync(ui, _logSink, progress, _cts.Token, minLogLevel));

            _lastResult = result;
            _lastPredictionDetails.Clear();
            _lastPredictionDetails.AddRange(result.Predictions);
            RenderPredictionPoints();
            var (correct, wrong) = CountPredictionCorrectness(_lastPredictionDetails);

            var confusion = BuildConfusionMatrix(_lastPredictionDetails);
            var suggestions = BuildSuggestions(ui, result, _lastTrainLoss, _bestValLoss, _bestValEpoch, result.CompletedEpochs);
            var statusText = result.EarlyStopped ? $"Completed (early stopped at epoch {result.CompletedEpochs})" : "Completed";
            TxtResult.Text = $"Training {statusText}{Environment.NewLine}Final Validation Loss: {result.ValidationLoss:F6}{Environment.NewLine}Final Accuracy: {result.Accuracy:P2}{Environment.NewLine}Correct: {correct} | Wrong: {wrong}{Environment.NewLine}{Environment.NewLine}{confusion}{Environment.NewLine}{Environment.NewLine}{suggestions}{Environment.NewLine}{Environment.NewLine}{result.Summary}";
            TxtRunSummary.Text = $"Run summary: {statusText} | Best val loss: {(_bestValEpoch > 0 ? _bestValLoss.ToString("F6") : "n/a")} (epoch {_bestValEpoch}) | Last train: {_lastTrainLoss:F6} | Last val: {(_bestValEpoch > 0 ? _lastValLoss.ToString("F6") : "n/a")} | Accuracy: {result.Accuracy:P2}";
            AddHistoryRow(ui, result.EarlyStopped ? "Early Stop" : "Completed", result.ValidationLoss, result.Accuracy, result.EarlyStopped ? $"Stopped @ {result.CompletedEpochs}, correct {correct}/{correct + wrong}" : $"Correct {correct}/{correct + wrong}");
            TxtConfigValidation.Text = result.EarlyStopped ? $"Early stopped at epoch {result.CompletedEpochs}. Loss={result.ValidationLoss:F6}, Accuracy={result.Accuracy:P2}" : $"Completed. Loss={result.ValidationLoss:F6}, Accuracy={result.Accuracy:P2}";
            TxtConfigValidation.Foreground = System.Windows.Media.Brushes.ForestGreen;
            SetRunState(RunState.Completed, result.EarlyStopped ? $"Early stopped @ epoch {result.CompletedEpochs}. Loss={result.ValidationLoss:F6}, Accuracy={result.Accuracy:P2}" : $"Done. Loss={result.ValidationLoss:F6}, Accuracy={result.Accuracy:P2}");
        }
        catch (OperationCanceledException)
        {
            TxtResult.Text = "Training cancelled.";
            TxtRunSummary.Text = $"Run summary: Cancelled | Best val loss: {(_bestValEpoch > 0 ? _bestValLoss.ToString("F6") : "n/a")} (epoch {_bestValEpoch}) | Last train: {_lastTrainLoss:F6} | Last val: {(_bestValEpoch > 0 ? _lastValLoss.ToString("F6") : "n/a")}";
            AddHistoryRow(ui, "Cancelled", _lastValLoss, float.NaN, "Cancelled by user");
            TxtConfigValidation.Text = "Training cancelled.";
            TxtConfigValidation.Foreground = System.Windows.Media.Brushes.DarkOrange;
            SetRunState(RunState.Cancelled, "Cancelled.");
        }
        catch (Exception ex)
        {
            TxtResult.Text = ex.ToString();
            TxtRunSummary.Text = $"Run summary: Failed | {ex.Message}";
            MainTabs.SelectedItem = TabLogs; ChkLogWarn.IsChecked = true;
            AddHistoryRow(ui, "Failed", float.NaN, float.NaN, ex.Message);
            TxtConfigValidation.Text = "Error: " + ex.Message;
            TxtConfigValidation.Foreground = System.Windows.Media.Brushes.Firebrick;
            SetRunState(RunState.Failed, "Error.");
        }
        finally
        {
            BtnRun.IsEnabled = _runState != RunState.Running && _runState != RunState.Cancelling;
            BtnStop.IsEnabled = false;
            _cts?.Dispose();
            _cts = null;
        }
    }

    private void MoveLayerUp_Click(object sender, RoutedEventArgs e) => MoveUp_Click(sender, e);
    private void MoveLayerDown_Click(object sender, RoutedEventArgs e) => MoveDown_Click(sender, e);

    private void BrowseCsv_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new Microsoft.Win32.OpenFileDialog
        {
            Filter = "CSV files (*.csv)|*.csv|All files (*.*)|*.*",
            Title = "Select classification CSV"
        };
        if (dlg.ShowDialog() == true)
        {
            TxtCustomPath.Text = dlg.FileName;
            UpdateConfigValidation();
        }
    }

    private void ResetDefaults_Click(object sender, RoutedEventArgs e)
    {
        CmbDataset.SelectedItem = "Spiral";
        CmbDifficulty.SelectedItem = "Medium";
        TxtSeed.Text = "42";
        TxtValidationSplit.Text = "0.2";
        TxtBatchSize.Text = "128";
        TxtEpochs.Text = "100";
        TxtLearningRate.Text = "0.01";
        TxtGradientClip.Text = "1.0";
        TxtAdamBeta1.Text = "0.9";
        TxtAdamBeta2.Text = "0.999";
        CmbOptimizer.SelectedItem = "Adam";
        CmbLoss.SelectedItem = "CategoricalCrossEntropy";
        ChkEarlyStopping.IsChecked = true;
        TxtEarlyStopPatience.Text = "5";
        TxtEarlyStopMinDelta.Text = "0";
        CmbRegularization.SelectedItem = "None";
        TxtRegularizationLambda.Text = "0.0001";
        CmbScheduler.SelectedItem = "None";
        TxtSchedulerDecayRate.Text = "0.95";
        TxtSchedulerDecaySteps.Text = "10";
        ChkUseBatchArena.IsChecked = true;
        ChkEnableCheckpointing.IsChecked = false;
        TxtCheckpointDirectory.Text = "checkpoints";
        TxtCheckpointInterval.Text = "10";
        LoadPreset("Spiral");
        ApplyDatasetDefaults("Spiral");
        UpdateOptimizerUi();
        UpdateRegularizationUi();
        UpdateSchedulerUi();
        UpdateConfigValidation();
        LblStatus.Text = "Defaults restored.";
    }

    private void UpdateConfigValidation()
    {
        if (TxtConfigValidation == null) return;
        try
        {
            var ui = CaptureUiConfig();
            var issues = ValidateConfig(ui);
            if (issues.Count == 0)
            {
                TxtConfigValidation.Text = "Config looks good.";
                TxtConfigValidation.Foreground = new System.Windows.Media.SolidColorBrush(System.Windows.Media.Color.FromRgb(0x2E, 0x7D, 0x32));
            }
            else
            {
                TxtConfigValidation.Text = "Config issues: " + string.Join(" | ", issues);
                TxtConfigValidation.Foreground = new System.Windows.Media.SolidColorBrush(System.Windows.Media.Color.FromRgb(0xB7, 0x1C, 0x1C));
            }
        }
        catch (Exception ex)
        {
            TxtConfigValidation.Text = "Config parse error: " + ex.Message;
            TxtConfigValidation.Foreground = new System.Windows.Media.SolidColorBrush(System.Windows.Media.Color.FromRgb(0xB7, 0x1C, 0x1C));
        }
    }

    private static List<string> ValidateConfig(UiRunConfig ui)
    {
        var issues = new List<string>();
        if (ui.Layers.Count == 0) { issues.Add("Add at least one layer."); return issues; }

        var planned = ui.Layers.Where(l => l.Type.Contains("(planned)", StringComparison.OrdinalIgnoreCase)).Select(l => l.Type).Distinct().ToList();
        if (planned.Count > 0) issues.Add($"Planned layer(s) not implemented yet: {string.Join(", ", planned)}. Remove them or replace with Dense/BatchNorm/Dropout.");

        bool isImageDataset = ui.Dataset.Contains("8x8", StringComparison.OrdinalIgnoreCase) && ui.Dataset.Contains("Conv2D", StringComparison.OrdinalIgnoreCase);
        int expectedInput = ui.Dataset switch { "XOR" or "Noisy XOR" or "Spiral" or "Circles" or "Moons" or "Gaussian Blobs" or "Concentric Rings" or "Checkerboard" or "Pinwheel" => 2, _ => ui.Layers[0].InputSize };
        int expectedOutput = ui.Dataset switch
        {
            "XOR" or "Noisy XOR" => 1,
            "Spiral" or "Gaussian Blobs" or "Concentric Rings" or "Pinwheel" => Math.Max(2, ui.SpiralClasses),
            "Circles" or "Moons" or "Checkerboard" or "Tiny Stripes (8x8, Conv2D)" or "Tiny Squares (8x8, Conv2D)" => 2,
            _ => ui.Layers[^1].OutputSize
        };

        if (!isImageDataset && ui.Layers[0].Type == "Dense" && ui.Layers[0].InputSize != expectedInput)
            issues.Add($"First Dense layer input should be {expectedInput} for {ui.Dataset}.");
        if (isImageDataset && ui.Layers[0].Type != "Conv2D")
            issues.Add("Image datasets should start with a Conv2D layer (NCHW input).");

        for (int i = 0; i < ui.Layers.Count; i++)
        {
            var l = ui.Layers[i];
            if (l.Type == "Dense")
            {
                if (l.InputSize <= 0) issues.Add($"Layer {i + 1} (Dense): input size must be > 0.");
                if (l.OutputSize <= 0) issues.Add($"Layer {i + 1} (Dense): output size must be > 0.");
            }
            if (l.Type == "Conv2D")
            {
                if (l.InputSize <= 0) issues.Add($"Layer {i + 1} (Conv2D): in channels must be > 0.");
                if (l.OutputSize <= 0) issues.Add($"Layer {i + 1} (Conv2D): out channels must be > 0.");
                if (l.KernelSize <= 0) issues.Add($"Layer {i + 1} (Conv2D): kernel size must be > 0.");
            }
        }

        for (int i = 1; i < ui.Layers.Count; i++)
        {
            var prev = ui.Layers[i - 1];
            var cur = ui.Layers[i];
            if (cur.Type == "Dense" && prev.Type == "Dense" && prev.OutputSize != cur.InputSize)
                issues.Add($"Layer {i + 1}: input {cur.InputSize} does not match previous output {prev.OutputSize}.");
            if (cur.Type == "Dense" && (prev.Type == "Conv2D" || prev.Type == "Flatten") && cur.InputSize <= 0)
                issues.Add($"Layer {i + 1} (Dense): input size must be set manually after Conv2D/Flatten (flattened feature count).");
        }

        var last = ui.Layers[^1];
        if (last.Type == "Dense" && last.OutputSize != expectedOutput)
            issues.Add($"Last Dense layer output should be {expectedOutput} for {ui.Dataset}.");

        if (ui.BatchSize <= 0) issues.Add("Batch size must be > 0.");
        if (ui.Epochs <= 0) issues.Add("Epochs must be > 0.");
        if (ui.LearningRate <= 0) issues.Add("Learning rate must be > 0.");
        if (ui.GradientClip < 0) issues.Add("Gradient clip must be >= 0 (0 disables clipping).");
        if (ui.EarlyStop && ui.EarlyStopPatience <= 0) issues.Add("Early stop patience must be > 0.");
        if (ui.EarlyStop && ui.EarlyStopMinDelta < 0) issues.Add("Early stop min delta must be >= 0.");
        if (ui.Optimizer == "Adam")
        {
            if (ui.AdamBeta1 <= 0 || ui.AdamBeta1 >= 1) issues.Add("Adam beta1 should be between 0 and 1.");
            if (ui.AdamBeta2 <= 0 || ui.AdamBeta2 >= 1) issues.Add("Adam beta2 should be between 0 and 1.");
        }
        if (ui.Regularization != "None" && ui.RegularizationLambda < 0) issues.Add("Regularization lambda must be >= 0.");
        if (ui.Scheduler == "ExponentialDecay")
        {
            if (ui.SchedulerDecayRate <= 0) issues.Add("Scheduler decay rate must be > 0.");
            if (ui.SchedulerDecaySteps <= 0) issues.Add("Scheduler decay steps must be > 0.");
        }
        if (ui.Dataset == "Custom (CSV)" && (ui.ValidationSplit <= 0 || ui.ValidationSplit >= 0.9f))
            issues.Add("Custom CSV validation split must be between 0 and 0.9.");
        if (ui.EnableCheckpointing)
        {
            if (string.IsNullOrWhiteSpace(ui.CheckpointDirectory)) issues.Add("Checkpoint folder is required when checkpointing is enabled.");
            if (ui.CheckpointInterval <= 0) issues.Add("Checkpoint interval must be > 0.");
        }
        return issues;
    }

    private UiRunConfig CaptureUiConfig()
    {
        int.TryParse(TxtSpiralSamples.Text, out var samples);
        int.TryParse(TxtSpiralClasses.Text, out var classes);
        int.TryParse(TxtSeed?.Text, out var seed);
        float.TryParse(TxtValidationSplit?.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var split);
        int.TryParse(TxtBatchSize.Text, out var batch);
        int.TryParse(TxtEpochs.Text, out var epochs);
        float.TryParse(TxtLearningRate.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var lr);
        int.TryParse(TxtEarlyStopPatience.Text, out var patience);
        float.TryParse(TxtEarlyStopMinDelta.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var minDelta);
        float.TryParse(TxtGradientClip?.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var gradClip);
        float.TryParse(TxtAdamBeta1?.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var beta1);
        float.TryParse(TxtAdamBeta2?.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var beta2);
        float.TryParse(TxtRegularizationLambda?.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var regLambda);
        float.TryParse(TxtSchedulerDecayRate?.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var decayRate);
        int.TryParse(TxtSchedulerDecaySteps?.Text, out var decaySteps);
        int.TryParse(TxtCheckpointInterval?.Text, out var ckptInterval);
        return new UiRunConfig
        {
            Dataset = CmbDataset.SelectedItem?.ToString() ?? "Spiral",
            Difficulty = CmbDifficulty.SelectedItem?.ToString() ?? "Medium",
            Loss = CmbLoss.SelectedItem?.ToString() ?? "CategoricalCrossEntropy",
            Optimizer = CmbOptimizer.SelectedItem?.ToString() ?? "Adam",
            LearningRate = lr <= 0 ? 0.01f : lr,
            Epochs = Math.Max(1, epochs),
            BatchSize = Math.Max(1, batch),
            EarlyStop = ChkEarlyStopping.IsChecked == true,
            EarlyStopPatience = Math.Max(1, patience <= 0 ? 5 : patience),
            EarlyStopMinDelta = Math.Max(0f, minDelta),
            GradientClip = gradClip < 0 ? 0f : gradClip,
            AdamBeta1 = beta1 <= 0 ? 0.9f : beta1,
            AdamBeta2 = beta2 <= 0 ? 0.999f : beta2,
            Regularization = CmbRegularization?.SelectedItem?.ToString() ?? "None",
            RegularizationLambda = regLambda <= 0 ? 0.0001f : regLambda,
            Scheduler = CmbScheduler?.SelectedItem?.ToString() ?? "None",
            SchedulerDecayRate = decayRate <= 0 ? 0.95f : decayRate,
            SchedulerDecaySteps = Math.Max(1, decaySteps <= 0 ? 10 : decaySteps),
            UseBatchArena = ChkUseBatchArena?.IsChecked == true,
            EnableCheckpointing = ChkEnableCheckpointing?.IsChecked == true,
            CheckpointDirectory = TxtCheckpointDirectory?.Text?.Trim() ?? "checkpoints",
            CheckpointInterval = Math.Max(1, ckptInterval <= 0 ? 10 : ckptInterval),
            SpiralSamples = Math.Max(10, samples),
            SpiralClasses = Math.Max(2, classes),
            SpiralSeed = seed,
            ValidationSplit = (split <= 0 || split >= 0.9f) ? 0.2f : split,
            CustomPath = TxtCustomPath.Text?.Trim() ?? "",
            Layers = Layers.Select(l => CopyLayerRow(l)).ToList()
        };
    }

    private void ReportProgress(ProgressInfo p)
    {
        PrgEpoch.Maximum = Math.Max(1, p.TotalEpochs);
        PrgEpoch.Value = Math.Min(p.Epoch, p.TotalEpochs);
        PrgBatch.Maximum = Math.Max(1, p.TotalBatches);
        PrgBatch.Value = Math.Min(Math.Max(0, p.Batch), p.TotalBatches);
        LblStatus.Text = $"Epoch {p.Epoch}/{p.TotalEpochs} Batch {Math.Max(0, p.Batch)}/{p.TotalBatches} Loss={p.Loss:F6}";

        bool shouldDraw = false;
        if (p.Batch < 0)
        {
            var valText = p.HasValidation ? $"Val: {p.Loss:F6}" : "Val: n/a";
            AppendProgressLine($"Epoch {p.Epoch}/{p.TotalEpochs} - Train: {p.TrainLoss:F6} | {valText} | LR: {p.LearningRate:G4} | {p.EpochSeconds:F2}s");
            _lastTrainLoss = p.TrainLoss;
            if (p.HasValidation)
            {
                _validationLossPoints.Add((p.Epoch, p.Loss));
                _lastValLoss = p.Loss;
                if (p.Loss < _bestValLoss) { _bestValLoss = p.Loss; _bestValEpoch = p.Epoch; }
            }
            if (p.Snapshot != null)
            {
                _predictionSnapshots.Add(p.Snapshot);
                SldPredictionSnapshot.Minimum = 0;
                SldPredictionSnapshot.Maximum = _predictionSnapshots.Count - 1;
                SldPredictionSnapshot.Value = _predictionSnapshots.Count - 1; // triggers render
                TxtSnapshotInfo.Text = $"{_predictionSnapshots.Count}/{_predictionSnapshots.Count}";
            }
            TxtRunSummary.Text = $"Run summary: Epoch {p.Epoch}/{p.TotalEpochs} | Best val: {(_bestValEpoch > 0 ? _bestValLoss.ToString("F6") : "n/a")} (ep {_bestValEpoch}) | Last train: {_lastTrainLoss:F6} | Last val: {(_bestValEpoch > 0 ? _lastValLoss.ToString("F6") : "n/a")}";
            shouldDraw = true;
        }
        else
        {
            _batchStep++;
            _batchLossPoints.Add((_batchStep, p.Loss));
            const int maxBatchPoints = 2000;
            if (_batchLossPoints.Count > maxBatchPoints)
                _batchLossPoints.RemoveRange(0, _batchLossPoints.Count - maxBatchPoints);

            shouldDraw = (DateTime.UtcNow - _lastChartDrawUtc).TotalMilliseconds >= 100;
        }

        if (shouldDraw)
        {
            _lastChartDrawUtc = DateTime.UtcNow;
            DrawChart();
        }
    }

    private readonly Queue<string> _progressLines = new();
    private const int MaxProgressLines = 1000;

    private void AppendProgressLine(string line)
    {
        _progressLines.Enqueue(line);
        while (_progressLines.Count > MaxProgressLines)
            _progressLines.Dequeue();

        if (_progressLines.Count % 5 == 0 || _progressLines.Count <= 5)
            TxtProgress.Text = string.Join(Environment.NewLine, _progressLines);
    }

    private void RefreshVisibleLogs()
    {
        if (GridLogs == null) return;
        bool showInfo = ChkLogInfo?.IsChecked == true;
        bool showDebug = ChkLogDebug?.IsChecked == true;
        bool showTrace = ChkLogTrace?.IsChecked == true;
        bool showWarnErr = ChkLogWarn?.IsChecked == true;
        string filter = TxtFilterLogs?.Text?.Trim() ?? string.Empty;

        VisibleLogs.Clear();
        void AddRange(ObservableCollection<LogRow> src, bool show)
        {
            if (!show) return;
            foreach (var row in src)
            {
                if (filter.Length == 0 || row.Message.Contains(filter, StringComparison.OrdinalIgnoreCase) || row.Category.Contains(filter, StringComparison.OrdinalIgnoreCase) || row.Level.Contains(filter, StringComparison.OrdinalIgnoreCase))
                    VisibleLogs.Add(row);
            }
        }

        AddRange(ErrorLogs, showWarnErr);
        AddRange(InfoLogs, showInfo);
        AddRange(DebugLogs, showDebug);
        AddRange(TraceLogs, showTrace);

        var sorted = VisibleLogs.OrderBy(r => r.Time).ToList();
        VisibleLogs.Clear();
        foreach (var r in sorted) VisibleLogs.Add(r);

        GridLogs.ItemsSource = VisibleLogs;
        if (ChkAutoScrollLogs?.IsChecked == true && VisibleLogs.Count > 0)
            GridLogs.ScrollIntoView(VisibleLogs[^1]);
    }

    private void ClearLogBuffers()
    {
        _logSink.Clear();
        _progressLines.Clear();
        InfoLogs.Clear(); DebugLogs.Clear(); TraceLogs.Clear(); ErrorLogs.Clear(); VisibleLogs.Clear(); TxtProgress.Clear();
    }

    private void FlushLogs()
    {
        const int maxPerFlush = 250;
        int processed = 0;

        while (processed < maxPerFlush && _logSink.TryDequeue(out var entry) && entry != null)
        {
            processed++;
            var row = new LogRow
            {
                Time = entry.Timestamp.ToString("HH:mm:ss.fff"),
                Level = entry.Level.ToString(),
                Category = entry.Category,
                Scopes = entry.Scopes,
                Message = entry.Message
            };
            switch (entry.Level)
            {
                case LogLevel.Trace: AppendLog(TraceLogs, row, 2000); break;
                case LogLevel.Debug: AppendLog(DebugLogs, row, 2000); break;
                case LogLevel.Information: AppendLog(InfoLogs, row, 3000); break;
                default: AppendLog(ErrorLogs, row, 3000); break;
            }
        }

        if (processed == 0) return;

        RefreshVisibleLogs();
    }

    private static void AppendLog(ObservableCollection<LogRow> target, LogRow row, int maxRows)
    {
        target.Add(row);
        while (target.Count > maxRows)
            target.RemoveAt(0);
    }

    private static void RefreshLogsView(System.Windows.Controls.DataGrid grid, ObservableCollection<LogRow> source, System.Windows.Controls.CheckBox autoScroll, System.Windows.Controls.TextBox filterBox)
    {
        bool hasFilter = !string.IsNullOrWhiteSpace(filterBox.Text);
        if (hasFilter)
        {
            ApplyLogFilter(grid, source, filterBox.Text);
        }

        if (autoScroll.IsChecked == true && !hasFilter && source.Count > 0)
        {
            grid.ScrollIntoView(source[^1]);
        }
    }

    private void PreviewDataset_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var ui = CaptureUiConfig();
            var data = HyperAI_WPF.Services.DatasetFactory.Build(ui);
            if (data.TrainData.Rank != 2 || data.TrainData.Shape[1] < 1)
            {
                TxtPreviewInfo.Text = $"Dataset: {data.Name}. {data.Details}. Scatter preview is available for 2D feature datasets; image datasets are shown by training metrics/prediction counts.";
                ChartRenderer.DrawScatter(PlotDatasetPreview, "", new List<(double x, double y, int label)>(), showLegend: false);
                return;
            }
            var points = new List<(double x, double y, int label)>();
            int n = Math.Min(data.TrainData.Shape[0], 2000);
            int step = Math.Max(1, data.TrainData.Shape[0] / n);
            for (int i = 0; i < data.TrainData.Shape[0]; i += step)
            {
                double x = Convert.ToDouble(data.TrainData[i, 0]);
                double y = data.TrainData.Shape[1] > 1 ? Convert.ToDouble(data.TrainData[i, 1]) : 0.0;
                int label = ArgMaxLabel(data.TrainLabels, i);
                points.Add((x, y, label));
            }
            ChartRenderer.DrawScatter(PlotDatasetPreview, "", points, showLegend: true, smallLegend: true);
            TxtPreviewInfo.Text = $"Showing {points.Count} points from {data.Name}. {data.Details}";
        }
        catch (Exception ex)
        {
            TxtPreviewInfo.Text = "Preview failed: " + ex.Message;
        }
    }

    private static int ArgMaxLabel(HyperMath.src.Core.Tensor.Tensor<float> labels, int row)
    {
        int best = 0; float bestV = labels[row, 0];
        for (int j = 1; j < labels.Shape[1]; j++) { float v = labels[row, j]; if (v > bestV) { bestV = v; best = j; } }
        return best;
    }

    private void PredictionSnapshot_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!IsLoaded || _predictionSnapshots.Count == 0) return;
        int idx = (int)Math.Round(SldPredictionSnapshot.Value);
        idx = Math.Clamp(idx, 0, _predictionSnapshots.Count - 1);
        var snap = _predictionSnapshots[idx];
        _lastPredictionDetails.Clear();
        _lastPredictionDetails.AddRange(snap.Points);
        RenderPredictionPoints();
        var (correct, wrong) = CountPredictionCorrectness(_lastPredictionDetails);
        TxtSnapshotInfo.Text = $"{idx + 1}/{_predictionSnapshots.Count}";
    }

    private void RenderPredictionPoints()
    {
        _predictionPoints.Clear();
        bool showCorrectness = ChkShowCorrectness?.IsChecked == true;
        foreach (var p in _lastPredictionDetails)
        {
            int colorClass = showCorrectness ? (p.Predicted == p.Label ? 2 : 1) : p.Predicted;
            _predictionPoints.Add((p.X, p.Y, colorClass));
        }
        string title = showCorrectness ? "Validation predictions (green=correct, red=wrong)" : "Validation predictions (color = predicted class)";
        ChartRenderer.DrawScatter(PlotPredictions, "", _predictionPoints, showLegend: false);
    }

    private static string BuildSuggestions(UiRunConfig ui, RunResult result, float lastTrainLoss, float bestValLoss, int bestValEpoch, int completedEpochs)
    {
        var tips = new System.Collections.Generic.List<string>();
        float val = result.ValidationLoss;
        float train = lastTrainLoss;
        float gap = train > 0 ? (val - train) / Math.Max(train, 1e-6f) : 0f;

        if (result.EarlyStopped)
            tips.Add($"Early stopping triggered at epoch {completedEpochs}. If underfitting, increase patience/min-delta or train longer.");

        if (val > 0.3f && result.Accuracy < 0.80f)
            tips.Add("High loss / low accuracy: try a bigger network (more neurons/layers), lower learning rate (0.001-0.005), or more epochs.");

        if (val >= 0 && val < 0.02f && result.Accuracy > 0.98f)
            tips.Add("Looks very good. If this is unexpected, the dataset may be too easy (try harder difficulty).");

        if (gap > 0.35f && val > train)
            tips.Add("Validation loss is much higher than training loss (possible overfitting). Try a smaller network, more data, or add Dropout.");

        if (gap < -0.10f)
            tips.Add("Training loss is higher than validation loss (can happen with dropout/noise). Check if Dropout is too strong.");

        if (ui.LearningRate >= 0.02f && val > 0.05f)
            tips.Add("Learning rate may be high. Try 0.01 or 0.001 for smoother convergence.");

        if (ui.Optimizer == "SGD" && val > 0.05f)
            tips.Add("SGD can be slower here. Try Adam for faster convergence.");

        if (ui.Dataset is "Circles" or "Moons" or "Spiral" && ui.Layers.Count(l => l.Type == "Dense") < 3)
            tips.Add("This dataset is non-linear; 3+ Dense layers usually learn better.");

        if (ui.Dataset == "Gaussian Blobs" && val < 0.02f)
            tips.Add("Blobs are often easy. Increase difficulty or classes to make it more challenging.");

        if (bestValEpoch > 0 && completedEpochs - bestValEpoch > 20 && !result.EarlyStopped)
            tips.Add("Validation stopped improving long ago. Enable early stopping or reduce epochs.");

        if (tips.Count == 0)
            tips.Add("No obvious issues. Try changing LR, width/depth, or difficulty to compare.");

        return "Suggestions:" + Environment.NewLine + string.Join(Environment.NewLine, tips.Select(t => "- " + t));
    }
    private static string BuildConfusionMatrix(System.Collections.Generic.List<ScatterPoint> points)
    {
        if (points.Count == 0) return "No prediction data.";
        int maxClass = 0;
        foreach (var p in points) { if (p.Label > maxClass) maxClass = p.Label; if (p.Predicted > maxClass) maxClass = p.Predicted; }
        int size = maxClass + 1;
        var counts = new int[size, size];
        foreach (var p in points)
        {
            if (p.Label >= 0 && p.Label < size && p.Predicted >= 0 && p.Predicted < size)
                counts[p.Label, p.Predicted]++;
        }
        var sb = new System.Text.StringBuilder();
        sb.AppendLine("Confusion matrix (rows=actual, cols=predicted):");
        sb.Append("actual\\pred".PadRight(14));
        for (int c = 0; c < size; c++) sb.Append($"P{c}".PadLeft(8));
        sb.AppendLine();
        for (int r = 0; r < size; r++)
        {
            sb.Append($"A{r}".PadRight(14));
            for (int c = 0; c < size; c++) sb.Append(counts[r, c].ToString().PadLeft(8));
            sb.AppendLine();
        }
        return sb.ToString().TrimEnd();
    }
    private static (int correct, int wrong) CountPredictionCorrectness(System.Collections.Generic.List<ScatterPoint> points)
    {
        int correct = 0;
        foreach (var p in points) if (p.Predicted == p.Label) correct++;
        return (correct, points.Count - correct);
    }

    private void PredictionView_Checked(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded) return;
        RenderPredictionPoints();
        var (correct, wrong) = CountPredictionCorrectness(_lastPredictionDetails);
    }

    private void AddHistoryRow(UiRunConfig ui, string status, float valLoss, float accuracy, string note)
    {
        RunHistory.Insert(0, new RunHistoryRow
        {
            Time = DateTime.Now.ToString("HH:mm:ss"),
            Dataset = ui.Dataset,
            Status = status,
            ValLoss = float.IsNaN(valLoss) ? "-" : valLoss.ToString("F6"),
            Accuracy = float.IsNaN(accuracy) ? "-" : accuracy.ToString("P2"),
            Epochs = ui.Epochs,
            BatchSize = ui.BatchSize,
            LearningRate = ui.LearningRate.ToString(CultureInfo.InvariantCulture),
            Note = note
        });
        while (RunHistory.Count > 50) RunHistory.RemoveAt(RunHistory.Count - 1);
    }

    private void ClearHistory_Click(object sender, RoutedEventArgs e) => RunHistory.Clear();

    private void ExportResult_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            if (_lastResult == null)
            {
                MessageBox.Show(this, "No completed training result to export yet.", "Export Result", MessageBoxButton.OK, MessageBoxImage.Information);
                return;
            }
            var dlg = new SaveFileDialog { Filter = "JSON report (*.json)|*.json|All files (*.*)|*.*", FileName = "hyperai-run-result.json" };
            if (dlg.ShowDialog(this) != true) return;
            var payload = new
            {
                exportedAt = DateTime.Now.ToString("o"),
                config = _lastRunConfig,
                result = new { _lastResult.ValidationLoss, _lastResult.Accuracy, _lastResult.Summary },
                predictionSummary = new
                {
                    total = _lastPredictionDetails.Count,
                    correct = CountPredictionCorrectness(_lastPredictionDetails).correct,
                    wrong = CountPredictionCorrectness(_lastPredictionDetails).wrong,
                    confusionMatrix = BuildConfusionMatrix(_lastPredictionDetails)
                }
            };
            var json = System.Text.Json.JsonSerializer.Serialize(payload, new System.Text.Json.JsonSerializerOptions { WriteIndented = true });
            System.IO.File.WriteAllText(dlg.FileName, json);
            LblStatus.Text = "Result exported.";
        }
        catch (Exception ex)
        {
            MainTabs.SelectedItem = TabLogs; ChkLogWarn.IsChecked = true;
            MessageBox.Show(this, ex.Message, "Export failed", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }
    private static string HistoryFilePath
    {
        get
        {
            var dir = System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "HyperAI");
            System.IO.Directory.CreateDirectory(dir);
            return System.IO.Path.Combine(dir, "run-history.json");
        }
    }

    private void LoadHistoryFromDisk()
    {
        try
        {
            _loadingHistory = true;
            var path = HistoryFilePath;
            if (!System.IO.File.Exists(path)) return;
            var json = System.IO.File.ReadAllText(path);
            var items = System.Text.Json.JsonSerializer.Deserialize<System.Collections.Generic.List<RunHistoryRow>>(json);
            if (items == null) return;
            RunHistory.Clear();
            foreach (var item in items.Take(50)) RunHistory.Add(item);
        }
        catch { /* ignore corrupted history */ }
        finally { _loadingHistory = false; }
    }

    private static string UiSettingsFilePath
    {
        get
        {
            var dir = System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "HyperAI");
            System.IO.Directory.CreateDirectory(dir);
            return System.IO.Path.Combine(dir, "ui-settings.json");
        }
    }

    private sealed class UiSettings
    {
        public System.Collections.Generic.Dictionary<string, bool> LogColumns { get; set; } = new();
        public System.Collections.Generic.Dictionary<string, bool> HistoryColumns { get; set; } = new();
    }

    private readonly System.Collections.Generic.Dictionary<System.Windows.Controls.ListView, System.Collections.Generic.List<System.Windows.Controls.GridViewColumn>> _allColumns = new();

    private System.Collections.Generic.List<System.Windows.Controls.GridViewColumn> GetAllColumns(System.Windows.Controls.ListView list)
    {
        if (_allColumns.TryGetValue(list, out var cols)) return cols;
        if (list.View is not System.Windows.Controls.GridView gv) return new();
        cols = gv.Columns.ToList();
        _allColumns[list] = cols;
        return cols;
    }

    private static bool IsColumnVisible(System.Windows.Controls.ListView list, System.Windows.Controls.GridViewColumn col)
        => list.View is System.Windows.Controls.GridView gv && gv.Columns.Contains(col);

    private static void SetColumnVisible(System.Windows.Controls.ListView list, System.Collections.Generic.List<System.Windows.Controls.GridViewColumn> allCols, System.Windows.Controls.GridViewColumn col, bool visible)
    {
        if (list.View is not System.Windows.Controls.GridView gv) return;
        bool isVisible = gv.Columns.Contains(col);
        if (visible && !isVisible)
        {
            // insert at original position
            int targetIndex = allCols.IndexOf(col);
            int insertAt = 0;
            for (int i = 0; i < targetIndex; i++)
            {
                if (gv.Columns.Contains(allCols[i])) insertAt++;
            }
            gv.Columns.Insert(Math.Min(insertAt, gv.Columns.Count), col);
        }
        else if (!visible && isVisible)
        {
            gv.Columns.Remove(col);
        }
    }

    private void SaveUiSettings()
    {
        try
        {
            var s = new UiSettings();
            var logsAll = GetAllColumns(GridLogs);
            foreach (var col in logsAll) s.LogColumns[col.Header?.ToString() ?? ""] = IsColumnVisible(GridLogs, col);
            var histAll = GetAllColumns(GridHistory);
            foreach (var col in histAll) s.HistoryColumns[col.Header?.ToString() ?? ""] = IsColumnVisible(GridHistory, col);
            var json = System.Text.Json.JsonSerializer.Serialize(s, new System.Text.Json.JsonSerializerOptions { WriteIndented = true });
            System.IO.File.WriteAllText(UiSettingsFilePath, json);
        }
        catch { }
    }

    private void LoadUiSettings()
    {
        try
        {
            var path = UiSettingsFilePath;
            if (!System.IO.File.Exists(path)) return;
            var json = System.IO.File.ReadAllText(path);
            var s = System.Text.Json.JsonSerializer.Deserialize<UiSettings>(json);
            if (s == null) return;
            ApplyColumnSettings(GridLogs, s.LogColumns);
            ApplyColumnSettings(GridHistory, s.HistoryColumns);
        }
        catch { }
    }

    private void ApplyColumnSettings(System.Windows.Controls.ListView list, System.Collections.Generic.Dictionary<string, bool> settings)
    {
        if (settings == null) return;
        var all = GetAllColumns(list);
        foreach (var col in all)
        {
            var key = col.Header?.ToString() ?? "";
            if (settings.TryGetValue(key, out var visible))
                SetColumnVisible(list, all, col, visible);
        }
    }

    private void ShowColumnsEditor(System.Windows.Controls.ListView list, FrameworkElement? anchor = null)
    {
        var all = GetAllColumns(list);
        var sp = new System.Windows.Controls.StackPanel { Margin = new Thickness(10) };
        sp.Children.Add(new System.Windows.Controls.TextBlock { Text = "Columns", FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 0, 0, 8) });
        foreach (var col in all)
        {
            var captured = col;
            var cb = new System.Windows.Controls.CheckBox { Content = col.Header?.ToString() ?? "(column)", IsChecked = IsColumnVisible(list, captured), Margin = new Thickness(0, 3, 0, 3), MinWidth = 140 };
            cb.Checked += (_, _) => { SetColumnVisible(list, all, captured, true); SaveUiSettings(); };
            cb.Unchecked += (_, _) => { SetColumnVisible(list, all, captured, false); SaveUiSettings(); };
            sp.Children.Add(cb);
        }
        var border = new System.Windows.Controls.Border
        {
            Background = (System.Windows.Media.Brush)FindResource("ApplicationBackgroundBrush"),
            BorderBrush = (System.Windows.Media.Brush)FindResource("ControlElevationBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(8),
            Child = sp,
            Padding = new Thickness(4),
            MinWidth = 180
        };
        var popup = new System.Windows.Controls.Primitives.Popup
        {
            PlacementTarget = anchor ?? (FrameworkElement)list,
            Placement = System.Windows.Controls.Primitives.PlacementMode.Bottom,
            StaysOpen = false,
            Child = border,
            AllowsTransparency = true,
            PopupAnimation = System.Windows.Controls.Primitives.PopupAnimation.Fade
        };
        popup.IsOpen = true;
    }

    private void LogColumns_Click(object sender, RoutedEventArgs e) => ShowColumnsEditor(GridLogs, sender as FrameworkElement);
    private void HistoryColumns_Click(object sender, RoutedEventArgs e) => ShowColumnsEditor(GridHistory, sender as FrameworkElement);
    private void SaveHistoryToDisk()
    {
        if (_loadingHistory) return;
        try
        {
            var json = System.Text.Json.JsonSerializer.Serialize(RunHistory.ToList(), new System.Text.Json.JsonSerializerOptions { WriteIndented = true });
            System.IO.File.WriteAllText(HistoryFilePath, json);
        }
        catch { /* don't block UI on history save */ }
    }
    private void SaveConfig_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var dlg = new SaveFileDialog { Filter = "JSON config (*.json)|*.json|All files (*.*)|*.*", FileName = "hyperai-run-config.json" };
            if (dlg.ShowDialog(this) != true) return;
            var cfg = CaptureUiConfig();
            var json = System.Text.Json.JsonSerializer.Serialize(cfg, new System.Text.Json.JsonSerializerOptions { WriteIndented = true });
            System.IO.File.WriteAllText(dlg.FileName, json);
            LblStatus.Text = "Config saved.";
        }
        catch (Exception ex)
        {
            MainTabs.SelectedItem = TabLogs; ChkLogWarn.IsChecked = true;
            MessageBox.Show(this, ex.Message, "Save config failed", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void LoadConfig_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var dlg = new OpenFileDialog { Filter = "JSON config (*.json)|*.json|All files (*.*)|*.*" };
            if (dlg.ShowDialog(this) != true) return;
            var json = System.IO.File.ReadAllText(dlg.FileName);
            var cfg = System.Text.Json.JsonSerializer.Deserialize<UiRunConfig>(json);
            if (cfg == null) throw new InvalidOperationException("Config file was empty or invalid.");
            ApplyUiConfig(cfg);
            LblStatus.Text = "Config loaded.";
        }
        catch (Exception ex)
        {
            MainTabs.SelectedItem = TabLogs; ChkLogWarn.IsChecked = true;
            MessageBox.Show(this, ex.Message, "Load config failed", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void ApplyUiConfig(UiRunConfig cfg)
    {
        CmbDataset.SelectedItem = cfg.Dataset;
        CmbDifficulty.SelectedItem = string.IsNullOrWhiteSpace(cfg.Difficulty) ? "Medium" : cfg.Difficulty;
        TxtSpiralSamples.Text = cfg.SpiralSamples.ToString();
        TxtSpiralClasses.Text = cfg.SpiralClasses.ToString();
        if (TxtSeed != null) TxtSeed.Text = cfg.SpiralSeed.ToString();
        if (TxtValidationSplit != null) TxtValidationSplit.Text = cfg.ValidationSplit.ToString(CultureInfo.InvariantCulture);
        TxtCustomPath.Text = cfg.CustomPath ?? "";
        TxtBatchSize.Text = cfg.BatchSize.ToString();
        TxtEpochs.Text = cfg.Epochs.ToString();
        TxtLearningRate.Text = cfg.LearningRate.ToString(CultureInfo.InvariantCulture);
        ChkEarlyStopping.IsChecked = cfg.EarlyStop;
        TxtEarlyStopPatience.Text = Math.Max(1, cfg.EarlyStopPatience).ToString();
        TxtEarlyStopMinDelta.Text = Math.Max(0f, cfg.EarlyStopMinDelta).ToString(CultureInfo.InvariantCulture);
        CmbOptimizer.SelectedItem = cfg.Optimizer;
        CmbLoss.SelectedItem = cfg.Loss;
        if (TxtGradientClip != null) TxtGradientClip.Text = cfg.GradientClip.ToString(CultureInfo.InvariantCulture);
        if (TxtAdamBeta1 != null) TxtAdamBeta1.Text = cfg.AdamBeta1.ToString(CultureInfo.InvariantCulture);
        if (TxtAdamBeta2 != null) TxtAdamBeta2.Text = cfg.AdamBeta2.ToString(CultureInfo.InvariantCulture);
        if (CmbRegularization != null) CmbRegularization.SelectedItem = string.IsNullOrWhiteSpace(cfg.Regularization) ? "None" : cfg.Regularization;
        if (TxtRegularizationLambda != null) TxtRegularizationLambda.Text = cfg.RegularizationLambda.ToString(CultureInfo.InvariantCulture);
        if (CmbScheduler != null) CmbScheduler.SelectedItem = string.IsNullOrWhiteSpace(cfg.Scheduler) ? "None" : cfg.Scheduler;
        if (TxtSchedulerDecayRate != null) TxtSchedulerDecayRate.Text = cfg.SchedulerDecayRate.ToString(CultureInfo.InvariantCulture);
        if (TxtSchedulerDecaySteps != null) TxtSchedulerDecaySteps.Text = Math.Max(1, cfg.SchedulerDecaySteps).ToString();
        if (ChkUseBatchArena != null) ChkUseBatchArena.IsChecked = cfg.UseBatchArena;
        if (ChkEnableCheckpointing != null) ChkEnableCheckpointing.IsChecked = cfg.EnableCheckpointing;
        if (TxtCheckpointDirectory != null) TxtCheckpointDirectory.Text = string.IsNullOrWhiteSpace(cfg.CheckpointDirectory) ? "checkpoints" : cfg.CheckpointDirectory;
        if (TxtCheckpointInterval != null) TxtCheckpointInterval.Text = Math.Max(1, cfg.CheckpointInterval).ToString();

        Layers.Clear();
        if (cfg.Layers != null)
        {
            foreach (var l in cfg.Layers)
                Layers.Add(CopyLayerRow(l));
        }
        SyncLayerSizes(0);
        UpdateNetworkMap();
        ApplyDatasetDefaults(cfg.Dataset ?? "Spiral");
        // restore values that ApplyDatasetDefaults may override
        TxtSpiralSamples.Text = cfg.SpiralSamples.ToString();
        TxtSpiralClasses.Text = cfg.SpiralClasses.ToString();
        if (TxtSeed != null) TxtSeed.Text = cfg.SpiralSeed.ToString();
        if (TxtValidationSplit != null) TxtValidationSplit.Text = cfg.ValidationSplit.ToString(CultureInfo.InvariantCulture);
        TxtBatchSize.Text = cfg.BatchSize.ToString();
        TxtEpochs.Text = cfg.Epochs.ToString();
        TxtLearningRate.Text = cfg.LearningRate.ToString(CultureInfo.InvariantCulture);
        ChkEarlyStopping.IsChecked = cfg.EarlyStop;
        TxtEarlyStopPatience.Text = Math.Max(1, cfg.EarlyStopPatience).ToString();
        TxtEarlyStopMinDelta.Text = Math.Max(0f, cfg.EarlyStopMinDelta).ToString(CultureInfo.InvariantCulture);
        CmbOptimizer.SelectedItem = cfg.Optimizer;
        CmbLoss.SelectedItem = cfg.Loss;
        if (TxtGradientClip != null) TxtGradientClip.Text = cfg.GradientClip.ToString(CultureInfo.InvariantCulture);
        if (TxtAdamBeta1 != null) TxtAdamBeta1.Text = cfg.AdamBeta1.ToString(CultureInfo.InvariantCulture);
        if (TxtAdamBeta2 != null) TxtAdamBeta2.Text = cfg.AdamBeta2.ToString(CultureInfo.InvariantCulture);
        if (CmbRegularization != null) CmbRegularization.SelectedItem = string.IsNullOrWhiteSpace(cfg.Regularization) ? "None" : cfg.Regularization;
        if (TxtRegularizationLambda != null) TxtRegularizationLambda.Text = cfg.RegularizationLambda.ToString(CultureInfo.InvariantCulture);
        if (CmbScheduler != null) CmbScheduler.SelectedItem = string.IsNullOrWhiteSpace(cfg.Scheduler) ? "None" : cfg.Scheduler;
        if (TxtSchedulerDecayRate != null) TxtSchedulerDecayRate.Text = cfg.SchedulerDecayRate.ToString(CultureInfo.InvariantCulture);
        if (TxtSchedulerDecaySteps != null) TxtSchedulerDecaySteps.Text = Math.Max(1, cfg.SchedulerDecaySteps).ToString();
        if (ChkUseBatchArena != null) ChkUseBatchArena.IsChecked = cfg.UseBatchArena;
        if (ChkEnableCheckpointing != null) ChkEnableCheckpointing.IsChecked = cfg.EnableCheckpointing;
        if (TxtCheckpointDirectory != null) TxtCheckpointDirectory.Text = string.IsNullOrWhiteSpace(cfg.CheckpointDirectory) ? "checkpoints" : cfg.CheckpointDirectory;
        if (TxtCheckpointInterval != null) TxtCheckpointInterval.Text = Math.Max(1, cfg.CheckpointInterval).ToString();
        UpdateOptimizerUi();
        UpdateRegularizationUi();
        UpdateSchedulerUi();
        UpdateConfigValidation();
    }
}






































