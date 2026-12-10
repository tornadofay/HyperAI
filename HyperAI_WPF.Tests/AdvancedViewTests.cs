using System.Reflection;
using System.Runtime.ExceptionServices;
using System.Windows;
using System.Windows.Controls;
using HyperAI_WPF.Views;

namespace HyperAI_WPF.Tests;

[TestClass]
[DoNotParallelize]
public sealed class AdvancedViewTests
{
    [TestMethod]
    public void AdvancedView_PreservesRuntimeCheckpointingAndNotes()
    {
        RunOnSta(() =>
        {
            var view = new AdvancedView();

            Assert.IsTrue(view.ChkUseBatchArenaView.IsChecked == true);
            Assert.IsFalse(view.ChkEnableCheckpointingView.IsChecked == true);
            Assert.AreEqual("checkpoints", view.TxtCheckpointDirectoryView.Text);
            Assert.AreEqual(10.0, view.TxtCheckpointIntervalView.Value);
            Assert.AreEqual(1.0, view.TxtCheckpointIntervalView.Minimum);
            Assert.AreEqual(1.0, view.TxtCheckpointIntervalView.SmallChange);

            var groups = FindLogicalChildren<GroupBox>(view).ToList();
            CollectionAssert.Contains(groups.Select(g => g.Header?.ToString()).ToList(), "Runtime / memory");
            CollectionAssert.Contains(groups.Select(g => g.Header?.ToString()).ToList(), "Checkpointing");
            CollectionAssert.Contains(groups.Select(g => g.Header?.ToString()).ToList(), "Notes");

            var texts = FindLogicalChildren<TextBlock>(view).Select(t => t.Text).Concat(FindLogicalChildren<CheckBox>(view).Select(c => c.Content?.ToString() ?? "")).ToList();
            CollectionAssert.Contains(texts, "Use batch tensor arena (faster, less GC pressure)");
            CollectionAssert.Contains(texts, "Batch arena is safe with the current serial batch execution. Keep enabled unless debugging memory/lifetime issues.");
            CollectionAssert.Contains(texts, "Enable checkpoint saving during training");
            CollectionAssert.Contains(texts, "Checkpoint folder");
            CollectionAssert.Contains(texts, "Save every N epochs");
            CollectionAssert.Contains(texts, "Saves model checkpoints via Trainer/NeuralNetwork checkpoint API.");

            var notes = FindLogicalChildren<TextBlock>(view).Single(t => t.Text.Contains("Exposed from current API", StringComparison.Ordinal));
            Assert.IsTrue(notes.Text.Contains("Adam betas, gradient clipping, L1/L2 regularization, exponential LR decay, batch arena, and checkpointing", StringComparison.Ordinal));
            Assert.IsTrue(notes.Text.Contains("SGD momentum, Adam epsilon, LR plateau scheduler, per-layer bias/initializer params UI, and parallel batch training (>1)", StringComparison.Ordinal));
            Assert.IsNotNull(view.Content as ScrollViewer);
        });
    }

    [TestMethod]
    public void AdvancedView_CaptureUiConfig_ReflectsViewModelConfiguration()
    {
        RunOnSta(() =>
        {
            using var temporary = new TemporaryLocalAppData();
            var window = new HyperAI_WPF.MainWindow();
            try
            {
                window.Show();
                var view = (AdvancedView)(window.FindName("AdvancedView") ?? throw new InvalidOperationException("AdvancedView not found."));
                var vm = (HyperAI_WPF.ViewModels.TrainingConfigurationViewModel)view.DataContext;

                vm.UseBatchArena = false;
                vm.EnableCheckpointing = true;
                vm.CheckpointDirectory = "checkpoint-dir";
                vm.CheckpointInterval = 3;

                var cfg = (HyperAI_WPF.Models.UiRunConfig)InvokePrivate(window, "CaptureUiConfig")!;

                Assert.IsFalse(cfg.UseBatchArena);
                Assert.IsTrue(cfg.EnableCheckpointing);
                Assert.AreEqual("checkpoint-dir", cfg.CheckpointDirectory);
                Assert.AreEqual(3, cfg.CheckpointInterval);
            }
            finally { window.Close(); }
        });
    }

    private static object? InvokePrivate(object target, string methodName, params object?[] args)
    {
        try
        {
            var method = target.GetType().GetMethod(methodName, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"Method {methodName} not found.");
            return method.Invoke(target, args);
        }
        catch (TargetInvocationException ex) when (ex.InnerException != null)
        {
            ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
            throw;
        }
    }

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
