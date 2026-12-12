using System.IO;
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
public sealed class HistoryViewTests
{
    [TestMethod]
    public void HistoryView_PreservesOriginalHistoryGridAndColumns()
    {
        RunOnSta(() =>
        {
            var view = new HistoryView();
            var list = view.GridHistoryView;
            var gridView = list.View as GridView;

            Assert.IsNotNull(list);
            Assert.IsNotNull(gridView);
            Assert.AreEqual(1.0, list.BorderThickness.Left);
            var borderBrush = list.BorderBrush as System.Windows.Media.SolidColorBrush;
            Assert.IsNotNull(borderBrush);
            var expectedBorderColor = (System.Windows.Media.Color)System.Windows.Media.ColorConverter.ConvertFromString("#D9DEE5")!;
            Assert.AreEqual(expectedBorderColor, borderBrush.Color);

            var expected = new (string Header, string Binding, double Width)[]
            {
                ("Time", "Time", 140),
                ("Dataset", "Dataset", 110),
                ("Status", "Status", 90),
                ("Val Loss", "ValLoss", 90),
                ("Accuracy", "Accuracy", 90),
                ("Epochs", "Epochs", 70),
                ("Batch", "BatchSize", 70),
                ("LR", "LearningRate", 80),
                ("Note", "Note", 260)
            };

            Assert.AreEqual(expected.Length, gridView.Columns.Count);
            for (int i = 0; i < expected.Length; i++)
            {
                var col = gridView.Columns[i];
                Assert.AreEqual(expected[i].Header, col.Header?.ToString(), $"Column {i} header");
                Assert.AreEqual(expected[i].Width, col.Width, $"Column {i} width");
                var binding = col.DisplayMemberBinding as Binding;
                Assert.IsNotNull(binding, $"Column {i} binding");
                Assert.AreEqual(expected[i].Binding, binding.Path.Path, $"Column {i} binding path");
            }
        });
    }

    [TestMethod]
    public void HistoryView_PreservesDockPanelAndClearButtonContent()
    {
        RunOnSta(() =>
        {
            var view = new HistoryView();
            var buttons = FindVisualLogicalChildren<Button>(view).ToList();
            var clear = buttons.SingleOrDefault(b => b.Content?.ToString() == "Clear History");
            var hint = FindVisualLogicalChildren<TextBlock>(view).SingleOrDefault(t => t.Text == "Recent training runs (saved automatically).");

            Assert.IsNotNull(clear);
            Assert.AreEqual(10.0, clear.Padding.Left);
            Assert.AreEqual(4.0, clear.Padding.Top);
            Assert.AreEqual(10.0, clear.Padding.Right);
            Assert.AreEqual(4.0, clear.Padding.Bottom);
            Assert.IsNotNull(hint);
            Assert.AreEqual(10.0, hint.Margin.Left);
            Assert.AreEqual(RunHistoryStore.DefaultFilePath, hint.ToolTip?.ToString());
        });
    }

    [TestMethod]
    public void HistoryView_LoadAndContinueButtonsUseCommandsAndSelectionBinding()
    {
        RunOnSta(() =>
        {
            var temp = Path.Combine(Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(temp);
            Window? window = null;
            try
            {
                _ = Application.Current ?? new Application();
                var view = new HistoryView { DataContext = new HistoryViewModel(Path.Combine(temp, "run-history.json")) };
                window = new Window { Content = view, Width = 800, Height = 600 };
                window.Show();
                view.UpdateLayout();

                var buttons = FindVisualLogicalChildren<Button>(view).ToList();
                var load = buttons.SingleOrDefault(b => b.Content?.ToString() == "Load Selected");
                var cont = buttons.SingleOrDefault(b => b.Content?.ToString() == "Continue Training");

                Assert.IsNotNull(load);
                Assert.IsNotNull(cont);
                Assert.IsNotNull(load.Command, "Load Selected should use a command.");
                Assert.IsNotNull(cont.Command, "Continue Training should use a command.");

                var binding = BindingOperations.GetBinding(view.GridHistoryView, Selector.SelectedItemProperty);
                Assert.IsNotNull(binding, "The history list should bind its selection.");
                Assert.AreEqual("SelectedRow", binding.Path.Path);
                Assert.AreEqual(BindingMode.TwoWay, binding.Mode);
            }
            finally
            {
                window?.Close();
                try { Directory.Delete(temp, recursive: true); } catch { }
            }
        });
    }

    [TestMethod]
    public void HistoryView_ClearHistoryClick_ForwardsToMainWindow()
    {
        RunOnSta(() =>
        {
            var temporaryData = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
            var previousLocalAppData = Environment.GetEnvironmentVariable("LOCALAPPDATA");
            var previousHistoryDir = Environment.GetEnvironmentVariable("HYPERAI_HISTORY_DIR");
            System.IO.Directory.CreateDirectory(temporaryData);
            Environment.SetEnvironmentVariable("LOCALAPPDATA", temporaryData);
            Environment.SetEnvironmentVariable("HYPERAI_HISTORY_DIR", System.IO.Path.Combine(temporaryData, "history"));
            HyperAI_WPF.MainWindow? window = null;
            try
            {
                var app = Application.Current ?? new Application();
                _ = app;
                window = new HyperAI_WPF.MainWindow();
                window.Show();
                var historyField = typeof(HyperAI_WPF.MainWindow).GetField("_historyViewModel", BindingFlags.Instance | BindingFlags.NonPublic)
                    ?? throw new InvalidOperationException("_historyViewModel not found.");
                var history = (HyperAI_WPF.ViewModels.HistoryViewModel)(historyField.GetValue(window) ?? throw new InvalidOperationException("HistoryViewModel null."));
                history.ClearHistory();
                history.AddHistoryRow(new RunHistoryRow { Dataset = "Spiral" });
                Assert.AreEqual(1, history.History.Count);

                var mainTabs = (TabControl)(window.FindName("MainTabs") ?? throw new InvalidOperationException("MainTabs not found."));
                mainTabs.SelectedItem = mainTabs.Items.OfType<TabItem>().First(item => item.Header?.ToString() == "History");
                window.UpdateLayout();

                var view = window.FindName("HistoryView") as HistoryView
                    ?? throw new InvalidOperationException("HistoryView not found.");
                var clear = FindVisualLogicalChildren<Button>(view).Single(b => b.Content?.ToString() == "Clear History");
                Assert.IsNotNull(clear.Command, "Clear History should use a command.");
                Assert.IsTrue(clear.Command.CanExecute(clear.CommandParameter));
                clear.Command.Execute(clear.CommandParameter);

                Assert.AreEqual(0, history.History.Count);
            }
            finally
            {
                window?.Close();
                Environment.SetEnvironmentVariable("LOCALAPPDATA", previousLocalAppData);
                Environment.SetEnvironmentVariable("HYPERAI_HISTORY_DIR", previousHistoryDir);
                try { System.IO.Directory.Delete(temporaryData, recursive: true); } catch { }
            }
        });
    }

    [TestMethod]
    public void MainWindow_LoadsPersistedHistoryOnStartup()
    {
        RunOnSta(() =>
        {
            var temporaryData = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
            var previousLocalAppData = Environment.GetEnvironmentVariable("LOCALAPPDATA");
            var previousHistoryDir = Environment.GetEnvironmentVariable("HYPERAI_HISTORY_DIR");
            var historyDirectory = System.IO.Path.Combine(temporaryData, "history");
            System.IO.Directory.CreateDirectory(historyDirectory);
            Environment.SetEnvironmentVariable("LOCALAPPDATA", temporaryData);
            Environment.SetEnvironmentVariable("HYPERAI_HISTORY_DIR", historyDirectory);

            HyperAI_WPF.MainWindow? window = null;
            try
            {
                RunHistoryStore.Save(
                [
                    new RunHistoryRow { Time = "12:00:00", Dataset = "Spiral", Status = "Completed", Note = "persisted" }
                ],
                System.IO.Path.Combine(historyDirectory, "run-history.json"));

                var app = Application.Current ?? new Application();
                _ = app;
                window = new HyperAI_WPF.MainWindow();
                window.Show();

                var historyField = typeof(HyperAI_WPF.MainWindow).GetField("_historyViewModel", BindingFlags.Instance | BindingFlags.NonPublic)
                    ?? throw new InvalidOperationException("_historyViewModel not found.");
                var history = (HyperAI_WPF.ViewModels.HistoryViewModel)(historyField.GetValue(window) ?? throw new InvalidOperationException("HistoryViewModel null."));
                Assert.AreEqual(1, history.History.Count);
                Assert.AreEqual("Spiral", history.History[0].Dataset);
                Assert.AreEqual("persisted", history.History[0].Note);

                var mainTabs = (TabControl)(window.FindName("MainTabs") ?? throw new InvalidOperationException("MainTabs not found."));
                mainTabs.SelectedItem = mainTabs.Items.OfType<TabItem>().First(item => item.Header?.ToString() == "History");
                window.UpdateLayout();

                var view = window.FindName("HistoryView") as HistoryView
                    ?? throw new InvalidOperationException("HistoryView not found.");
                Assert.AreEqual(1, view.GridHistoryView.Items.Count);
            }
            finally
            {
                window?.Close();
                Environment.SetEnvironmentVariable("LOCALAPPDATA", previousLocalAppData);
                Environment.SetEnvironmentVariable("HYPERAI_HISTORY_DIR", previousHistoryDir);
                try { System.IO.Directory.Delete(temporaryData, recursive: true); } catch { }
            }
        });
    }

    private static IEnumerable<T> FindVisualLogicalChildren<T>(DependencyObject root) where T : DependencyObject
    {
        if (root is T match) yield return match;

        foreach (var logical in LogicalTreeHelper.GetChildren(root))
        {
            if (logical is DependencyObject dependencyObject && !ReferenceEquals(dependencyObject, root))
            {
                foreach (var found in FindVisualLogicalChildren<T>(dependencyObject)) yield return found;
            }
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
