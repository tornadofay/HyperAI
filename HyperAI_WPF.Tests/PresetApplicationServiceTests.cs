using System.Reflection;
using System.Runtime.ExceptionServices;
using System.Windows;
using System.Windows.Controls;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class PresetApplicationServiceTests
{
    [TestMethod]
    public void ResetDefaultsPlan_PreservesNonPresetDefaults()
    {
        var p = ResetDefaultsPlan.Create();

        Assert.AreEqual("Spiral", p.Dataset);
        Assert.AreEqual("Medium", p.Difficulty);
        Assert.AreEqual(42, p.SpiralSeed);
        Assert.AreEqual(0.2f, p.ValidationSplit);
        Assert.AreEqual(1.0f, p.GradientClip);
        Assert.AreEqual(0.9f, p.AdamBeta1);
        Assert.AreEqual(0.999f, p.AdamBeta2);
        Assert.AreEqual("None", p.Regularization);
        Assert.AreEqual(0.0001f, p.RegularizationLambda);
        Assert.AreEqual("None", p.Scheduler);
        Assert.AreEqual(0.95f, p.SchedulerDecayRate);
        Assert.AreEqual(10, p.SchedulerDecaySteps);
        Assert.IsTrue(p.UseBatchArena);
        Assert.IsFalse(p.EnableCheckpointing);
        Assert.AreEqual("checkpoints", p.CheckpointDirectory);
        Assert.AreEqual(10, p.CheckpointInterval);
    }

    [TestMethod]
    public void ApplyRecommendedPreset_AppliesPresetThenDatasetDefaults()
    {
        var network = new NetworkViewModel();
        var dataset = new DatasetViewModel();
        var training = new TrainingConfigurationViewModel();
        var service = new PresetApplicationService(network, dataset, training);

        service.ApplyRecommendedPreset("Spiral");

        Assert.AreEqual(4, network.Layers.Count);
        Assert.AreEqual(3000, training.BatchSize); // Dataset defaults win over the network preset.
        Assert.AreEqual(200, training.Epochs);
        Assert.AreEqual(0.01f, training.LearningRate);
        Assert.AreEqual("CategoricalCrossEntropy", training.Loss);
        Assert.AreEqual("Adam", training.Optimizer);
        Assert.IsTrue(training.EarlyStop);
        Assert.AreEqual(20, training.EarlyStopPatience);
        Assert.AreEqual(0.0001f, training.EarlyStopMinDelta, 1e-9f);
    }

    [TestMethod]
    public void ApplyDatasetPreset_AppliesNetworkAndTrainingPresetOnly()
    {
        var network = new NetworkViewModel();
        var dataset = new DatasetViewModel();
        var training = new TrainingConfigurationViewModel();
        var service = new PresetApplicationService(network, dataset, training);

        service.ApplyDatasetPreset("Spiral");

        Assert.AreEqual(4, network.Layers.Count);
        Assert.AreEqual(256, training.BatchSize);
        Assert.AreEqual(300, training.Epochs);
        Assert.AreEqual(20, training.EarlyStopPatience);
    }

    [TestMethod]
    public void ApplyDatasetDefaults_UpdatesDefaultsWithoutReplacingLayers()
    {
        var network = new NetworkViewModel();
        network.Layers.Add(new LayerRow("Dense", 2, 7, "Relu", "He"));
        var dataset = new DatasetViewModel();
        var training = new TrainingConfigurationViewModel();
        var service = new PresetApplicationService(network, dataset, training);

        service.ApplyDatasetDefaults("XOR");

        Assert.AreEqual(1, network.Layers.Count);
        Assert.AreEqual(7, network.Layers[0].OutputSize);
        Assert.AreEqual("BinaryCrossEntropy", training.Loss);
        Assert.AreEqual(4, training.BatchSize);
        Assert.AreEqual(150, training.Epochs);
        Assert.AreEqual(2, dataset.SpiralClasses);
        Assert.IsFalse(dataset.DifficultyEnabled);
        Assert.IsFalse(dataset.SamplesEnabled);
    }

    [TestMethod]
    public void ApplyPresetFollowUp_NamedPresetUpdatesTrainingWithoutReplacingLayers()
    {
        var network = new NetworkViewModel();
        network.Layers.Add(new LayerRow("Dense", 2, 7, "Relu", "He"));
        var dataset = new DatasetViewModel();
        var training = new TrainingConfigurationViewModel();
        var service = new PresetApplicationService(network, dataset, training);
        var named = PresetFactory.CreateNamedNetworkPreset("Spiral", "MLP Small (fast)", classCount: 3);

        service.ApplyPresetFollowUp(new NetworkPresetApplication(
            "Named preset applied.",
            NetworkPresetFollowUp.NamedNetworkPreset,
            named));

        Assert.AreEqual(1, network.Layers.Count);
        Assert.AreEqual(120, training.Epochs);
        Assert.AreEqual(64, training.BatchSize);
        Assert.AreEqual(20, training.EarlyStopPatience);
    }

    [TestMethod]
    public void AttachNetworkPresetWorkflow_AppliesRecommendedFollowUpAndStatus()
    {
        var network = new NetworkViewModel
        {
            GetDataset = () => "Spiral",
            GetClassCount = () => 3
        };
        var dataset = new DatasetViewModel();
        var training = new TrainingConfigurationViewModel();
        var service = new PresetApplicationService(network, dataset, training);
        string? status = null;
        service.AttachNetworkPresetWorkflow(text => status = text);

        network.SelectedPreset = PresetFactory.RecommendedPreset;
        network.ApplySelectedPreset();

        Assert.AreEqual(4, network.Layers.Count);
        Assert.AreEqual(3000, training.BatchSize);
        Assert.AreEqual(200, training.Epochs);
        StringAssert.Contains(status, "Recommended preset applied for Spiral.");
    }

    [TestMethod]
    public void ResetToDefaults_RestoresPlanAndPresetValues()
    {
        var network = new NetworkViewModel();
        var dataset = new DatasetViewModel { SpiralSamples = 777, SpiralClasses = 4, SpiralSeed = 999, ValidationSplit = 0.75f, Difficulty = "Hard" };
        var training = new TrainingConfigurationViewModel
        {
            BatchSize = 999,
            Epochs = 999,
            LearningRate = 0.5f,
            GradientClip = 0.1f,
            AdamBeta1 = 0.1f,
            AdamBeta2 = 0.1f,
            Optimizer = "SGD",
            Loss = "MeanSquaredError",
            EarlyStop = false,
            EarlyStopPatience = 99,
            EarlyStopMinDelta = 1f,
            Regularization = "L2",
            RegularizationLambda = 1f,
            Scheduler = "ExponentialDecay",
            SchedulerDecayRate = 0.1f,
            SchedulerDecaySteps = 99,
            UseBatchArena = false,
            EnableCheckpointing = true,
            CheckpointDirectory = "custom-checkpoints",
            CheckpointInterval = 99
        };
        var service = new PresetApplicationService(network, dataset, training);

        service.ResetToDefaults();

        Assert.AreEqual("Spiral", dataset.SelectedDataset);
        Assert.AreEqual("Medium", dataset.Difficulty);
        Assert.AreEqual(42, dataset.SpiralSeed);
        Assert.AreEqual(0.2f, dataset.ValidationSplit, 1e-6f);
        Assert.AreEqual(777, dataset.SpiralSamples);
        Assert.AreEqual(4, dataset.SpiralClasses);

        Assert.AreEqual("Adam", training.Optimizer);
        Assert.AreEqual("CategoricalCrossEntropy", training.Loss);
        Assert.AreEqual("None", training.Regularization);
        Assert.AreEqual("None", training.Scheduler);
        Assert.AreEqual(3000, training.BatchSize);
        Assert.AreEqual(200, training.Epochs);
        Assert.AreEqual(0.01f, training.LearningRate, 1e-6f);
        Assert.AreEqual(0.9f, training.AdamBeta1, 1e-6f);
        Assert.AreEqual(0.999f, training.AdamBeta2, 1e-6f);
        Assert.AreEqual(1.0f, training.GradientClip, 1e-6f);
        Assert.AreEqual(20, training.EarlyStopPatience);
        Assert.AreEqual(0.0001f, training.EarlyStopMinDelta, 1e-9f);
        Assert.AreEqual(0.0001f, training.RegularizationLambda, 1e-9f);
        Assert.AreEqual(0.95f, training.SchedulerDecayRate, 1e-6f);
        Assert.AreEqual(10, training.SchedulerDecaySteps);
        Assert.AreEqual(10, training.CheckpointInterval);
        Assert.IsTrue(training.EarlyStop);
        Assert.IsTrue(training.UseBatchArena);
        Assert.IsFalse(training.EnableCheckpointing);
        Assert.AreEqual("checkpoints", training.CheckpointDirectory);
    }

    [TestMethod]
    public void MainWindow_ResetDefaultsClick_RestoresOriginalFieldsAndPreservesUntouchedDatasetFields()
    {
        RunOnSta(() =>
        {
            var previousLocalAppData = Environment.GetEnvironmentVariable("LOCALAPPDATA");
            var temporaryLocalAppData = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
            System.IO.Directory.CreateDirectory(temporaryLocalAppData);
            Environment.SetEnvironmentVariable("LOCALAPPDATA", temporaryLocalAppData);

            HyperAI_WPF.MainWindow? window = null;
            try
            {
                var app = Application.Current ?? new Application();
                _ = app;
                window = new HyperAI_WPF.MainWindow();
                window.Show();

                var dataset = (DatasetViewModel)((FrameworkElement)window.FindName("DatasetView")!).DataContext;
                var training = (TrainingConfigurationViewModel)((FrameworkElement)window.FindName("TrainingView")!).DataContext;

                // Drive the view models, the single source of truth.
                dataset.SelectedDataset = "XOR";
                dataset.Difficulty = "Hard";
                training.Optimizer = "SGD";
                training.Loss = "MeanSquaredError";
                training.Regularization = "L2";
                training.Scheduler = "ExponentialDecay";

                dataset.SpiralSeed = 999;
                dataset.ValidationSplit = 0.75f;
                training.BatchSize = 999;
                training.Epochs = 999;
                training.LearningRate = 0.5f;
                training.GradientClip = 0.1f;
                training.AdamBeta1 = 0.1f;
                training.AdamBeta2 = 0.1f;
                training.EarlyStopPatience = 99;
                training.EarlyStopMinDelta = 1f;
                training.RegularizationLambda = 1f;
                training.SchedulerDecayRate = 0.1f;
                training.SchedulerDecaySteps = 99;
                training.CheckpointInterval = 99;
                dataset.SpiralSamples = 777;
                dataset.SpiralClasses = 4;
                training.EarlyStop = false;
                training.UseBatchArena = false;
                training.EnableCheckpointing = true;
                training.CheckpointDirectory = "custom-checkpoints";
                FlushBindings();

                InvokeResetDefaults(window);
                FlushBindings();

                Assert.AreEqual("Spiral", dataset.SelectedDataset);
                Assert.AreEqual("Medium", dataset.Difficulty);
                Assert.AreEqual("Adam", training.Optimizer);
                Assert.AreEqual("CategoricalCrossEntropy", training.Loss);
                Assert.AreEqual("None", training.Regularization);
                Assert.AreEqual("None", training.Scheduler);

                Assert.AreEqual(42, dataset.SpiralSeed);
                Assert.AreEqual(0.2f, dataset.ValidationSplit, 1e-6f);
                Assert.AreEqual(3000, training.BatchSize);
                Assert.AreEqual(200, training.Epochs);
                Assert.AreEqual(0.01f, training.LearningRate, 1e-6f);
                Assert.AreEqual(0.9f, training.AdamBeta1, 1e-6f);
                Assert.AreEqual(0.999f, training.AdamBeta2, 1e-6f);
                Assert.AreEqual(1.0f, training.GradientClip, 1e-6f);
                Assert.AreEqual(20, training.EarlyStopPatience);
                Assert.AreEqual(0.0001f, training.EarlyStopMinDelta, 1e-9f);
                Assert.AreEqual(0.0001f, training.RegularizationLambda, 1e-9f);
                Assert.AreEqual(0.95f, training.SchedulerDecayRate, 1e-6f);
                Assert.AreEqual(10, training.SchedulerDecaySteps);
                Assert.AreEqual(10, training.CheckpointInterval);
                Assert.IsTrue(training.EarlyStop);
                Assert.IsTrue(training.UseBatchArena);
                Assert.IsFalse(training.EnableCheckpointing);
                Assert.AreEqual("checkpoints", training.CheckpointDirectory);

                // Reset does not clear these; dataset defaults leave samples intact and do not shrink classes.
                Assert.AreEqual(777, dataset.SpiralSamples);
                Assert.AreEqual(4, dataset.SpiralClasses);

                // Binding still reflects view-model state for the realized Dataset tab.
                Assert.AreEqual(42, GetNumber(window, "TxtSeed"));

                var dashboard = window.FindName("DashboardView") as HyperAI_WPF.Views.DashboardView;
                Assert.AreEqual("Defaults restored.", dashboard?.LblStatusView.Text);
            }
            finally
            {
                window?.Close();
                Environment.SetEnvironmentVariable("LOCALAPPDATA", previousLocalAppData);
                try { System.IO.Directory.Delete(temporaryLocalAppData, recursive: true); } catch { }
            }
        });
    }

    private static T GetControl<T>(HyperAI_WPF.MainWindow window, string name)
    {
        var generatedField = typeof(HyperAI_WPF.MainWindow).GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
        if (generatedField?.GetValue(window) is T localControl) return localControl;

        foreach (var viewName in new[] { "DatasetView", "NetworkView", "TrainingView", "AdvancedView", "DashboardView", "LogsView", "HistoryView", "ResultsView" })
        {
            if (window.FindName(viewName) is FrameworkElement view && view.FindName(name) is T childControl)
                return childControl;
        }

        throw new InvalidOperationException($"Control {name} not found.");
    }

    private static Wpf.Ui.Controls.NumberBox GetNumberBox(HyperAI_WPF.MainWindow window, string name) => GetControl<Wpf.Ui.Controls.NumberBox>(window, name);
    private static double GetNumber(HyperAI_WPF.MainWindow window, string name) => GetNumberBox(window, name).Value ?? 0;

    private static void InvokeResetDefaults(HyperAI_WPF.MainWindow window)
    {
        try
        {
            var method = typeof(HyperAI_WPF.MainWindow).GetMethod("ResetDefaults", BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException("ResetDefaults not found.");
            method.Invoke(window, null);
        }
        catch (TargetInvocationException ex) when (ex.InnerException != null)
        {
            ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
            throw;
        }
    }

    private static void FlushBindings()
        => System.Windows.Threading.Dispatcher.CurrentDispatcher.Invoke(() => { }, System.Windows.Threading.DispatcherPriority.Background);

    private static void RunOnSta(Action action)
    {
        Exception? error = null;
        var thread = new Thread(() =>
        {
            try { action(); }
            catch (Exception ex) { error = ex; }
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        thread.Join();

        if (error != null) ExceptionDispatchInfo.Capture(error).Throw();
    }
}
