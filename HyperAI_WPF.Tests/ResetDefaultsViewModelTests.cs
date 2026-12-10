using System.Reflection;
using System.Runtime.ExceptionServices;
using System.Windows;
using System.Windows.Controls;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class ResetDefaultsViewModelTests
{
    [TestMethod]
    public void CreatePlan_PreservesOriginalResetDefaults()
    {
        var p = ResetDefaultsViewModel.CreatePlan();

        Assert.AreEqual("Spiral", p.Dataset);
        Assert.AreEqual("Medium", p.Difficulty);
        Assert.AreEqual(42, p.SpiralSeed);
        Assert.AreEqual(0.2f, p.ValidationSplit);
        Assert.AreEqual(128, p.BatchSize);
        Assert.AreEqual(100, p.Epochs);
        Assert.AreEqual(0.01f, p.LearningRate);
        Assert.AreEqual(1.0f, p.GradientClip);
        Assert.AreEqual(0.9f, p.AdamBeta1);
        Assert.AreEqual(0.999f, p.AdamBeta2);
        Assert.AreEqual("Adam", p.Optimizer);
        Assert.AreEqual("CategoricalCrossEntropy", p.Loss);
        Assert.IsTrue(p.EarlyStop);
        Assert.AreEqual(5, p.EarlyStopPatience);
        Assert.AreEqual(0f, p.EarlyStopMinDelta);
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
    public void Apply_SetsPlanValuesThenRunsOrderedFollowUps()
    {
        var dataset = new DatasetViewModel();
        var training = new TrainingConfigurationViewModel();
        var calls = new List<string>();

        ResetDefaultsViewModel.Apply(
            dataset,
            training,
            name => calls.Add($"LoadPreset:{name}"),
            name => calls.Add($"ApplyDatasetDefaults:{name}"),
            () => calls.Add("UpdateConfigValidation"));

        var plan = ResetDefaultsViewModel.CreatePlan();

        Assert.AreEqual(plan.Dataset, dataset.SelectedDataset);
        Assert.AreEqual(plan.Difficulty, dataset.Difficulty);
        Assert.AreEqual(plan.SpiralSeed, dataset.SpiralSeed);
        Assert.AreEqual(plan.ValidationSplit, dataset.ValidationSplit);
        Assert.AreEqual(plan.BatchSize, training.BatchSize);
        Assert.AreEqual(plan.Epochs, training.Epochs);
        Assert.AreEqual(plan.LearningRate, training.LearningRate);
        Assert.AreEqual(plan.GradientClip, training.GradientClip);
        Assert.AreEqual(plan.AdamBeta1, training.AdamBeta1);
        Assert.AreEqual(plan.AdamBeta2, training.AdamBeta2);
        Assert.AreEqual(plan.Optimizer, training.Optimizer);
        Assert.AreEqual(plan.Loss, training.Loss);
        Assert.AreEqual(plan.EarlyStop, training.EarlyStop);
        Assert.AreEqual(plan.EarlyStopPatience, training.EarlyStopPatience);
        Assert.AreEqual(plan.EarlyStopMinDelta, training.EarlyStopMinDelta);
        Assert.AreEqual(plan.Regularization, training.Regularization);
        Assert.AreEqual(plan.RegularizationLambda, training.RegularizationLambda);
        Assert.AreEqual(plan.Scheduler, training.Scheduler);
        Assert.AreEqual(plan.SchedulerDecayRate, training.SchedulerDecayRate);
        Assert.AreEqual(plan.SchedulerDecaySteps, training.SchedulerDecaySteps);
        Assert.AreEqual(plan.UseBatchArena, training.UseBatchArena);
        Assert.AreEqual(plan.EnableCheckpointing, training.EnableCheckpointing);
        Assert.AreEqual(plan.CheckpointDirectory, training.CheckpointDirectory);
        Assert.AreEqual(plan.CheckpointInterval, training.CheckpointInterval);

        CollectionAssert.AreEqual(
            new[] { "LoadPreset:Spiral", "ApplyDatasetDefaults:Spiral", "UpdateConfigValidation" },
            calls);
    }

    [TestMethod]
    public void Apply_DoesNotDirectlyResetSamplesOrClassesBeyondDatasetDefaultsFollowUp()
    {
        var dataset = new DatasetViewModel { SpiralSamples = 777, SpiralClasses = 4 };
        var training = new TrainingConfigurationViewModel();
        var followUps = new List<string>();

        ResetDefaultsViewModel.Apply(
            dataset,
            training,
            name => followUps.Add($"LoadPreset:{name}"),
            name => followUps.Add($"ApplyDatasetDefaults:{name}"),
            () => { });

        Assert.AreEqual(777, dataset.SpiralSamples);
        Assert.AreEqual(4, dataset.SpiralClasses);
        Assert.IsTrue(followUps.Contains("ApplyDatasetDefaults:Spiral"));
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
                Assert.AreEqual(3000, training.BatchSize); // Reset 128 is overwritten by LoadPreset then ApplyDatasetDefaults("Spiral").
                Assert.AreEqual(200, training.Epochs); // Reset 100 is overwritten by LoadPreset then ApplyDatasetDefaults("Spiral").
                Assert.AreEqual(0.01f, training.LearningRate, 1e-6f);
                Assert.AreEqual(0.9f, training.AdamBeta1, 1e-6f);
                Assert.AreEqual(0.999f, training.AdamBeta2, 1e-6f);
                Assert.AreEqual(1.0f, training.GradientClip, 1e-6f);
                Assert.AreEqual(20, training.EarlyStopPatience); // LoadPreset("Spiral") overwrites reset patience.
                Assert.AreEqual(0.0001f, training.EarlyStopMinDelta, 1e-9f); // LoadPreset("Spiral") overwrites reset min-delta.
                Assert.AreEqual(0.0001f, training.RegularizationLambda, 1e-9f);
                Assert.AreEqual(0.95f, training.SchedulerDecayRate, 1e-6f);
                Assert.AreEqual(10, training.SchedulerDecaySteps);
                Assert.AreEqual(10, training.CheckpointInterval);
                Assert.IsTrue(training.EarlyStop);
                Assert.IsTrue(training.UseBatchArena);
                Assert.IsFalse(training.EnableCheckpointing);
                Assert.AreEqual("checkpoints", training.CheckpointDirectory);

                // Original reset does not clear these; ApplyDatasetDefaults("Spiral") leaves samples intact and only adjusts classes from 2 to 3.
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

