using System.Reflection;
using System.Runtime.ExceptionServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Data;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;
using HyperAI_WPF.ViewModels;
using HyperAI_WPF.Views;

namespace HyperAI_WPF.Tests;

[TestClass]
[DoNotParallelize]
public sealed class DashboardViewTests
{
    [TestMethod]
    public void DashboardView_PreservesOriginalProgressPredictionSnapshotAndChartControls()
    {
        RunOnSta(() =>
        {
            var view = new DashboardView();

            Assert.IsNotNull(view.PrgEpochView);
            Assert.IsNotNull(view.PrgBatchView);
            Assert.AreEqual(16.0, view.PrgEpochView.Height);
            Assert.IsNotNull(view.ChkShowCorrectnessView);
            Assert.AreEqual("Color by correct/wrong", view.ChkShowCorrectnessView.Content);
            Assert.IsTrue(view.ChkShowCorrectnessView.IsChecked == false);
            Assert.IsNotNull(view.SldPredictionSnapshotView);
            Assert.AreEqual(0.0, view.SldPredictionSnapshotView.Minimum);
            Assert.AreEqual(0.0, view.SldPredictionSnapshotView.Maximum);
            Assert.IsTrue(view.SldPredictionSnapshotView.IsSnapToTickEnabled);
            Assert.AreEqual(1.0, view.SldPredictionSnapshotView.TickFrequency);
            Assert.AreEqual("0/0", view.TxtSnapshotInfoView.Text);
            Assert.AreEqual(Visibility.Collapsed, view.TxtPreviewInfoView.Visibility);
            Assert.IsNotNull(view.PlotDatasetPreviewView);
            Assert.IsNotNull(view.PlotPredictionsView);
            Assert.IsNotNull(view.PlotValidationView);
            Assert.IsNotNull(view.PlotBatchView);
            Assert.IsNotNull(view.PlotSmoothedView);
            Assert.IsNotNull(view.PlotDeltaView);
        });
    }

    [TestMethod]
    public void DashboardView_PreservesOriginalHiddenLegacyControlsAndTexts()
    {
        RunOnSta(() =>
        {
            var view = new DashboardView();

            Assert.AreEqual("Ready", view.LblStatusView.Text);
            Assert.AreEqual("Dataset: (not loaded)", view.TxtDataSummaryView.Text);
            Assert.AreEqual(Visibility.Collapsed, view.TxtProgressView.Visibility);
            Assert.AreEqual(0.0, view.TxtProgressView.Width);
            Assert.AreEqual(0.0, view.TxtProgressView.Height);
            Assert.AreEqual("Epoch progress", FindNamedText(view, "Epoch progress"));
            Assert.AreEqual("Batch progress", FindNamedText(view, "Batch progress"));
            Assert.AreEqual("Dataset preview", FindNamedText(view, "Dataset preview"));
            Assert.AreEqual("Live model predictions", FindNamedText(view, "Live model predictions"));
            Assert.AreEqual("Validation loss", FindNamedText(view, "Validation loss"));
            Assert.AreEqual("Batch loss", FindNamedText(view, "Batch loss"));
            Assert.AreEqual("Smoothed batch loss", FindNamedText(view, "Smoothed batch loss"));
            Assert.AreEqual("Validation delta", FindNamedText(view, "Validation delta"));
        });
    }

    [TestMethod]
    public void ShowCorrectness_BindingRendersCorrectnessColoring()
    {
        RunOnSta(() =>
        {
            using var temporary = new TemporaryLocalAppData();
            var window = new HyperAI_WPF.MainWindow();
            try
            {
                window.Show();
                var view = (DashboardView)(window.FindName("DashboardView") ?? throw new InvalidOperationException("DashboardView not found."));
                var progress = GetProgress(window);
                progress.SetLastPredictionDetails(
                [
                    new ScatterPoint(0, 0, Label: 0, Predicted: 0),
                    new ScatterPoint(1, 1, Label: 0, Predicted: 1)
                ]);

                Assert.IsNotNull(BindingOperations.GetBindingExpression(view.ChkShowCorrectnessView, ToggleButton.IsCheckedProperty));

                progress.ShowCorrectness = true;

                Assert.IsTrue(view.ChkShowCorrectnessView.IsChecked);
                CollectionAssert.AreEqual(new[] { 2, 1 }, progress.PredictionPoints.Select(p => p.label).ToList());
            }
            finally { window.Close(); }
        });
    }

    [TestMethod]
    public void SnapshotIndex_BindingSelectsSnapshotAndRenders()
    {
        RunOnSta(() =>
        {
            using var temporary = new TemporaryLocalAppData();
            var window = new HyperAI_WPF.MainWindow();
            try
            {
                window.Show();
                var view = (DashboardView)(window.FindName("DashboardView") ?? throw new InvalidOperationException("DashboardView not found."));
                var progress = GetProgress(window);
                progress.PredictionSnapshots.Add(new PredictionSnapshot(1, [new ScatterPoint(0, 0, 0, 0)]));
                progress.PredictionSnapshots.Add(new PredictionSnapshot(2, [new ScatterPoint(1, 1, 1, 1), new ScatterPoint(2, 2, 1, 0)]));
                progress.SetSnapshotState(max: 1, index: 0, info: "1/2");
                view.UpdateLayout();

                Assert.IsNotNull(BindingOperations.GetBindingExpression(view.SldPredictionSnapshotView, RangeBase.ValueProperty));

                view.SldPredictionSnapshotView.Value = 1;

                Assert.AreEqual(1, progress.SnapshotIndex);
                Assert.AreEqual(2, progress.LastPredictionDetails.Count);
                Assert.AreEqual("2/2", progress.SnapshotInfo);
            }
            finally { window.Close(); }
        });
    }

    [TestMethod]
    public void Coordinator_ReportProgress_UpdatesBoundControlsWithoutClearingBindings()
    {
        RunOnSta(() =>
        {
            using var temporary = new TemporaryLocalAppData();
            var window = new HyperAI_WPF.MainWindow();
            try
            {
                window.Show();
                var view = (DashboardView)(window.FindName("DashboardView") ?? throw new InvalidOperationException("DashboardView not found."));
                var summary = (TextBlock)(window.FindName("TxtRunSummary") ?? throw new InvalidOperationException("TxtRunSummary not found."));
                var coordinator = GetCoordinator(window);
                var snapshot = new PredictionSnapshot(1, [new ScatterPoint(0, 0, Label: 0, Predicted: 0)]);

                coordinator.ReportProgress(new ProgressInfo(
                    Epoch: 1,
                    TotalEpochs: 10,
                    Batch: -1,
                    TotalBatches: 5,
                    Loss: 0.5f,
                    TrainLoss: 0.6f,
                    HasValidation: true,
                    Snapshot: snapshot));

                Assert.AreEqual(10.0, view.PrgEpochView.Maximum);
                Assert.AreEqual(1.0, view.PrgEpochView.Value);
                Assert.AreEqual(5.0, view.PrgBatchView.Maximum);
                Assert.AreEqual(0.0, view.PrgBatchView.Value);
                Assert.AreEqual(0.0, view.SldPredictionSnapshotView.Maximum);
                Assert.AreEqual(0.0, view.SldPredictionSnapshotView.Value);
                Assert.AreEqual("1/1", view.TxtSnapshotInfoView.Text);
                StringAssert.StartsWith(summary.Text, "Run summary: Epoch 1/10");

                Assert.IsNotNull(BindingOperations.GetBindingExpression(view.PrgEpochView, RangeBase.ValueProperty));
                Assert.IsNotNull(BindingOperations.GetBindingExpression(view.PrgBatchView, RangeBase.ValueProperty));
                Assert.IsNotNull(BindingOperations.GetBindingExpression(view.SldPredictionSnapshotView, RangeBase.MaximumProperty));
                Assert.IsNotNull(BindingOperations.GetBindingExpression(view.TxtSnapshotInfoView, TextBlock.TextProperty));
                Assert.IsNotNull(BindingOperations.GetBindingExpression(summary, TextBlock.TextProperty));
            }
            finally { window.Close(); }
        });
    }

    [TestMethod]
    public void ShowLogsWithWarnings_UpdatesViewModelAndKeepsWarningCheckBoxBound()
    {
        RunOnSta(() =>
        {
            using var temporary = new TemporaryLocalAppData();
            var window = new HyperAI_WPF.MainWindow();
            try
            {
                window.Show();
                var tabs = (TabControl)(window.FindName("MainTabs") ?? throw new InvalidOperationException("MainTabs not found."));
                var logTab = (TabItem)(window.FindName("TabLogs") ?? throw new InvalidOperationException("TabLogs not found."));
                var view = (LogsView)(window.FindName("LogsView") ?? throw new InvalidOperationException("LogsView not found."));
                var logs = GetLogs(window);

                tabs.SelectedItem = logTab;
                logs.ShowWarnErr = false;
                Assert.IsFalse(view.ChkLogWarnView.IsChecked);

                ((ITrainingRunUi)window).ShowLogsWithWarnings();

                Assert.IsTrue(logs.ShowWarnErr);
                Assert.IsTrue(view.ChkLogWarnView.IsChecked);
                Assert.IsNotNull(BindingOperations.GetBindingExpression(view.ChkLogWarnView, ToggleButton.IsCheckedProperty));
            }
            finally { window.Close(); }
        });
    }

    private static string FindNamedText(DependencyObject root, string text)
    {
        if (root is TextBlock block && block.Text == text) return block.Text;
        foreach (var logical in LogicalTreeHelper.GetChildren(root))
        {
            if (logical is DependencyObject child)
            {
                var found = FindNamedText(child, text);
                if (found.Length > 0) return found;
            }
        }
        return "";
    }

    private static HyperAI_WPF.ViewModels.ProgressViewModel GetProgress(HyperAI_WPF.MainWindow window)
    {
        var field = typeof(HyperAI_WPF.MainWindow).GetField("_progressViewModel", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("_progressViewModel not found.");
        return (HyperAI_WPF.ViewModels.ProgressViewModel)(field.GetValue(window) ?? throw new InvalidOperationException("ProgressViewModel null."));
    }

    private static TrainingRunCoordinator GetCoordinator(HyperAI_WPF.MainWindow window)
    {
        var field = typeof(HyperAI_WPF.MainWindow).GetField("_runCoordinator", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("_runCoordinator not found.");
        return (TrainingRunCoordinator)(field.GetValue(window) ?? throw new InvalidOperationException("Coordinator null."));
    }

    private static LogsViewModel GetLogs(HyperAI_WPF.MainWindow window)
    {
        var field = typeof(HyperAI_WPF.MainWindow).GetField("_logsViewModel", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("_logsViewModel not found.");
        return (LogsViewModel)(field.GetValue(window) ?? throw new InvalidOperationException("LogsViewModel null."));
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
