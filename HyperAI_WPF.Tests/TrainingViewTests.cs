using System.Runtime.ExceptionServices;
using System.Windows;
using System.Windows.Controls;
using HyperAI_WPF.Views;

namespace HyperAI_WPF.Tests;

[TestClass]
[DoNotParallelize]
public sealed class TrainingViewTests
{
    [TestMethod]
    public void TrainingView_PreservesCoreTrainingSettings()
    {
        RunOnSta(() =>
        {
            var view = new TrainingView();

            Assert.IsNotNull(view.CmbLossView);
            Assert.AreEqual(128.0, view.TxtBatchSizeView.Value);
            Assert.AreEqual(1.0, view.TxtBatchSizeView.Minimum);
            Assert.AreEqual(1.0, view.TxtBatchSizeView.SmallChange);
            Assert.AreEqual(100.0, view.TxtEpochsView.Value);
            Assert.AreEqual(1.0, view.TxtEpochsView.Minimum);
            Assert.AreEqual(1.0, view.TxtEpochsView.SmallChange);
            Assert.AreEqual(0.01, view.TxtLearningRateView.Value ?? 0, 1e-9);
            Assert.AreEqual(0.001, view.TxtLearningRateView.SmallChange, 1e-9);
            Assert.AreEqual(0.000001, view.TxtLearningRateView.Minimum, 1e-12);
            Assert.AreEqual(1.0, view.TxtGradientClipView.Value);
            Assert.AreEqual(0.1, view.TxtGradientClipView.SmallChange, 1e-9);
            Assert.AreEqual(0.0, view.TxtGradientClipView.Minimum);
        });
    }

    [TestMethod]
    public void TrainingView_PreservesOptimizerSettingsAndHint()
    {
        RunOnSta(() =>
        {
            var view = new TrainingView();

            Assert.IsNotNull(view.CmbOptimizerView);
            Assert.AreEqual(0.9, view.TxtAdamBeta1View.Value ?? 0, 1e-9);
            Assert.AreEqual(0.01, view.TxtAdamBeta1View.SmallChange, 1e-9);
            Assert.AreEqual(0.0, view.TxtAdamBeta1View.Minimum);
            Assert.AreEqual(0.999999, view.TxtAdamBeta1View.Maximum, 1e-9);
            Assert.AreEqual(0.999, view.TxtAdamBeta2View.Value ?? 0, 1e-9);
            Assert.AreEqual(0.001, view.TxtAdamBeta2View.SmallChange, 1e-9);
            Assert.AreEqual(0.0, view.TxtAdamBeta2View.Minimum);
            Assert.AreEqual(0.999999, view.TxtAdamBeta2View.Maximum, 1e-9);

            var hint = FindLogicalChildren<TextBlock>(view).Single(t => t.Text.Contains("Adam betas apply only", StringComparison.Ordinal));
            Assert.IsTrue(hint.Text.Contains("SGD uses learning rate only", StringComparison.Ordinal));
            Assert.IsTrue(hint.Text.Contains("momentum is not exposed", StringComparison.Ordinal));
            Assert.IsTrue(hint.TextWrapping == TextWrapping.Wrap);
        });
    }

    [TestMethod]
    public void TrainingView_PreservesEarlyStoppingSettings()
    {
        RunOnSta(() =>
        {
            var view = new TrainingView();

            Assert.IsTrue(view.ChkEarlyStoppingView.IsChecked == true);
            Assert.AreEqual(5.0, view.TxtEarlyStopPatienceView.Value);
            Assert.AreEqual(1.0, view.TxtEarlyStopPatienceView.Minimum);
            Assert.AreEqual(1.0, view.TxtEarlyStopPatienceView.SmallChange);
            Assert.AreEqual(0.0, view.TxtEarlyStopMinDeltaView.Value);
            Assert.AreEqual(0.0, view.TxtEarlyStopMinDeltaView.Minimum);
            Assert.AreEqual(0.0001, view.TxtEarlyStopMinDeltaView.SmallChange, 1e-9);
        });
    }

    [TestMethod]
    public void TrainingView_PreservesRegularizationSchedulerAndFormula()
    {
        RunOnSta(() =>
        {
            var view = new TrainingView();

            Assert.IsNotNull(view.CmbRegularizationView);
            Assert.AreEqual(0.0001, view.TxtRegularizationLambdaView.Value ?? 0, 1e-9);
            Assert.AreEqual(0.0001, view.TxtRegularizationLambdaView.SmallChange, 1e-9);
            Assert.AreEqual(0.0, view.TxtRegularizationLambdaView.Minimum);
            Assert.IsNotNull(view.CmbSchedulerView);
            Assert.AreEqual(0.95, view.TxtSchedulerDecayRateView.Value ?? 0, 1e-9);
            Assert.AreEqual(0.01, view.TxtSchedulerDecayRateView.SmallChange, 1e-9);
            Assert.AreEqual(0.000001, view.TxtSchedulerDecayRateView.Minimum, 1e-12);
            Assert.AreEqual(1.0, view.TxtSchedulerDecayRateView.Maximum, 1e-9);
            Assert.AreEqual(10.0, view.TxtSchedulerDecayStepsView.Value);
            Assert.AreEqual(1.0, view.TxtSchedulerDecayStepsView.Minimum);
            Assert.AreEqual(1.0, view.TxtSchedulerDecayStepsView.SmallChange);

            var formula = FindLogicalChildren<TextBlock>(view).Single(t => t.Text.Contains("Exponential decay", StringComparison.Ordinal));
            Assert.IsTrue(formula.Text.Contains("initial_lr * decay_rate^(epoch/decay_steps)", StringComparison.Ordinal));
        });
    }

    [TestMethod]
    public void TrainingView_PreservesOriginalGroupBoxesLabelsAndScrollViewer()
    {
        RunOnSta(() =>
        {
            var view = new TrainingView();
            var groups = FindLogicalChildren<GroupBox>(view).Select(g => g.Header?.ToString()).ToList();
            var texts = FindLogicalChildren<TextBlock>(view).Select(t => t.Text).ToList();

            CollectionAssert.Contains(groups, "Core training settings");
            CollectionAssert.Contains(groups, "Optimizer");
            CollectionAssert.Contains(groups, "Early stopping");
            CollectionAssert.Contains(groups, "Regularization & scheduler");
            Assert.IsNotNull(view.Content as ScrollViewer);

            string[] labels =
            [
                "Loss function",
                "Batch size",
                "Epochs",
                "Learning rate",
                "Gradient clip (0 = off)",
                "Optimizer",
                "Adam beta1",
                "Adam beta2",
                "Enable early stopping",
                "Early stop patience",
                "Early stop min delta",
                "Regularization",
                "Lambda",
                "LR scheduler",
                "Decay rate",
                "Decay steps (epochs)"
            ];
            foreach (var label in labels) CollectionAssert.Contains(texts.Concat(FindLogicalChildren<CheckBox>(view).Select(c => c.Content?.ToString() ?? "")).ToList(), label);
        });
    }

    [TestMethod]
    public void TrainingView_ViewModelSelection_RefreshesEnabledState()
    {
        RunOnSta(() =>
        {
            using var temporary = new TemporaryLocalAppData();
            var window = new HyperAI_WPF.MainWindow();
            try
            {
                window.Show();
                var view = (TrainingView)(window.FindName("TrainingView") ?? throw new InvalidOperationException("TrainingView not found."));
                var vm = (HyperAI_WPF.ViewModels.TrainingConfigurationViewModel)view.DataContext;

                vm.Optimizer = "SGD";
                FlushBindings();
                Assert.IsFalse(view.TxtAdamBeta1View.IsEnabled);
                Assert.IsFalse(view.TxtAdamBeta2View.IsEnabled);

                vm.Optimizer = "Adam";
                FlushBindings();
                Assert.IsTrue(view.TxtAdamBeta1View.IsEnabled);
                Assert.IsTrue(view.TxtAdamBeta2View.IsEnabled);

                vm.Regularization = "L1";
                FlushBindings();
                Assert.IsTrue(view.TxtRegularizationLambdaView.IsEnabled);

                vm.Regularization = "None";
                FlushBindings();
                Assert.IsFalse(view.TxtRegularizationLambdaView.IsEnabled);

                vm.Scheduler = "ExponentialDecay";
                FlushBindings();
                Assert.IsTrue(view.TxtSchedulerDecayRateView.IsEnabled);
                Assert.IsTrue(view.TxtSchedulerDecayStepsView.IsEnabled);

                vm.Scheduler = "None";
                FlushBindings();
                Assert.IsFalse(view.TxtSchedulerDecayRateView.IsEnabled);
                Assert.IsFalse(view.TxtSchedulerDecayStepsView.IsEnabled);
            }
            finally { window.Close(); }
        });
    }

    private static void FlushBindings()
        => System.Windows.Threading.Dispatcher.CurrentDispatcher.Invoke(() => { }, System.Windows.Threading.DispatcherPriority.DataBind);

    private static IEnumerable<T> FindLogicalChildren<T>(DependencyObject root) where T : DependencyObject
    {
        if (root is T match) yield return match;

        foreach (var logical in LogicalTreeHelper.GetChildren(root))
        {
            if (logical is DependencyObject child && !ReferenceEquals(child, root))
            {
                foreach (var found in FindLogicalChildren<T>(child)) yield return found;
            }
        }
    }

    private sealed class TemporaryLocalAppData : IDisposable
    {
        private readonly string _previous = Environment.GetEnvironmentVariable("LOCALAPPDATA") ?? "";
        private readonly bool _hadPrevious = Environment.GetEnvironmentVariable("LOCALAPPDATA") != null;
        private readonly string _temp = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));

        public TemporaryLocalAppData()
        {
            System.IO.Directory.CreateDirectory(_temp);
            Environment.SetEnvironmentVariable("LOCALAPPDATA", _temp);
        }

        public void Dispose()
        {
            Environment.SetEnvironmentVariable("LOCALAPPDATA", _hadPrevious ? _previous : null);
            try { System.IO.Directory.Delete(_temp, recursive: true); } catch { }
        }
    }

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
