using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;

namespace HyperAI_WPF.Tests;

[TestClass]
[DoNotParallelize]
public sealed class GridColumnsEditorTests
{
    [TestMethod]
    public void SetColumnVisible_RemovesAndRestoresAtOriginalPosition()
    {
        RunOnSta(() =>
        {
            var (list, all) = CreateList("GridLogs", "Time", "Level", "Source", "Scope", "Message");

            GridColumnsEditor.SetColumnVisible(list, all, all[0], false);
            GridColumnsEditor.SetColumnVisible(list, all, all[2], false);
            GridColumnsEditor.SetColumnVisible(list, all, all[4], false);
            GridColumnsEditor.SetColumnVisible(list, all, all[2], true);
            GridColumnsEditor.SetColumnVisible(list, all, all[0], true);
            GridColumnsEditor.SetColumnVisible(list, all, all[4], true);

            var headers = VisibleHeaders(list);
            CollectionAssert.AreEqual(new[] { "Time", "Level", "Source", "Scope", "Message" }, headers);
        });
    }

    [TestMethod]
    public void SetColumnVisible_HidesColumnWithoutChangingOthers()
    {
        RunOnSta(() =>
        {
            var (list, all) = CreateList("GridLogs", "Time", "Level", "Source");

            GridColumnsEditor.SetColumnVisible(list, all, all[1], false);

            CollectionAssert.AreEqual(new[] { "Time", "Source" }, VisibleHeaders(list));
        });
    }

    [TestMethod]
    public void SaveThenLoad_PersistsLogAndHistoryColumnVisibility()
    {
        RunOnSta(() =>
        {
            var temp = CreateTempPath();
            try
            {
                var editor = new GridColumnsEditor(temp);
                var (logs, logsAll) = CreateList("GridLogs", "Time", "Level", "Source", "Scope", "Message");
                var (history, historyAll) = CreateList("GridHistory", "Time", "Dataset", "Status", "Accuracy", "Epochs", "Batch", "LR", "Note");

                // Cache original columns before hiding any, matching MainWindow initialization.
                _ = editor.GetAllColumns(logs);
                _ = editor.GetAllColumns(history);

                GridColumnsEditor.SetColumnVisible(logs, logsAll, logsAll[1], false); // Level
                GridColumnsEditor.SetColumnVisible(logs, logsAll, logsAll[3], false); // Scope
                GridColumnsEditor.SetColumnVisible(history, historyAll, historyAll[0], false); // Time
                GridColumnsEditor.SetColumnVisible(history, historyAll, historyAll[7], false); // Note

                editor.Save(logs, history);

                var json = File.ReadAllText(temp);
                var saved = JsonSerializer.Deserialize<GridColumnsEditor.UiSettings>(json);
                Assert.IsNotNull(saved);
                Assert.IsFalse(saved.LogColumns["Level"]);
                Assert.IsTrue(saved.LogColumns["Message"]);
                Assert.IsFalse(saved.HistoryColumns["Time"]);
                Assert.IsTrue(saved.HistoryColumns["Dataset"]);
                Assert.IsFalse(saved.HistoryColumns["Note"]);

                var restoredEditor = new GridColumnsEditor(temp);
                var (restoredLogs, _) = CreateList("GridLogs", "Time", "Level", "Source", "Scope", "Message");
                var (restoredHistory, _) = CreateList("GridHistory", "Time", "Dataset", "Status", "Accuracy", "Epochs", "Batch", "LR", "Note");

                restoredEditor.Load(restoredLogs, restoredHistory);

                CollectionAssert.AreEqual(new[] { "Time", "Source", "Message" }, VisibleHeaders(restoredLogs));
                CollectionAssert.AreEqual(new[] { "Dataset", "Status", "Accuracy", "Epochs", "Batch", "LR" }, VisibleHeaders(restoredHistory));
            }
            finally
            {
                DeleteTemp(temp);
            }
        });
    }

    [TestMethod]
    public void Load_MissingCorruptedOrNullSettings_LeavesDefaultsUntouched()
    {
        RunOnSta(() =>
        {
            var temp = CreateTempPath();
            try
            {
                var (logs, _) = CreateList("GridLogs", "Time", "Level");
                var (history, _) = CreateList("GridHistory", "Time", "Dataset");
                var editor = new GridColumnsEditor(temp);

                editor.Load(logs, history);
                Assert.AreEqual(2, logs.View == null ? 0 : ((GridView)logs.View).Columns.Count);

                File.WriteAllText(temp, "{ not json");
                editor.Load(logs, history);

                File.WriteAllText(temp, "null");
                editor.Load(logs, history);

                Assert.AreEqual(2, logs.View == null ? 0 : ((GridView)logs.View).Columns.Count);
                Assert.AreEqual(2, history.View == null ? 0 : ((GridView)history.View).Columns.Count);
            }
            finally
            {
                DeleteTemp(temp);
            }
        });
    }

    [TestMethod]
    public void Save_CreatesDirectoryAndWritesIndentedJson()
    {
        RunOnSta(() =>
        {
            var root = Path.Combine(Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
            var nested = Path.Combine(root, "nested", "ui-settings.json");
            try
            {
                var editor = new GridColumnsEditor(nested);
                var (logs, _) = CreateList("GridLogs", "Time");
                var (history, _) = CreateList("GridHistory", "Time");

                editor.Save(logs, history);

                Assert.IsTrue(File.Exists(nested));
                var json = File.ReadAllText(nested);
                StringAssert.Contains(json, Environment.NewLine);
            }
            finally
            {
                try { if (Directory.Exists(root)) Directory.Delete(root, recursive: true); } catch { }
            }
        });
    }

    [TestMethod]
    public void ShowColumnsEditor_CreatesCheckboxPerColumnAndToggleSaves()
    {
        RunOnSta(() =>
        {
            var temp = CreateTempPath();
            try
            {
                var app = Application.Current ?? new Application();
                app.Resources["ApplicationBackgroundBrush"] = System.Windows.Media.Brushes.White;
                app.Resources["ControlElevationBorderBrush"] = System.Windows.Media.Brushes.Black;
                var editor = new GridColumnsEditor(temp);
                var (logs, _) = CreateList("GridLogs", "Time", "Level", "Source");
                bool saveCalled = false;

                var popup = editor.ShowColumnsEditor(logs, anchor: logs, save: () => saveCalled = true);

                var border = popup.Child as Border;
                var panel = border?.Child as StackPanel;
                Assert.IsNotNull(panel);
                var checkboxes = panel.Children.OfType<CheckBox>().ToList();
                Assert.AreEqual(3, checkboxes.Count); // One checkbox per column; heading is a TextBlock.
                checkboxes[0].IsChecked = false;

                Assert.IsTrue(saveCalled);
                Assert.IsFalse(GridColumnsEditor.IsColumnVisible(logs, editor.GetAllColumns(logs)[0]));
            }
            finally
            {
                DeleteTemp(temp);
            }
        });
    }

    private static (ListView list, List<GridViewColumn> all) CreateList(string name, params string[] headers)
    {
        var list = new ListView { Name = name, View = new GridView() };
        var gridView = (GridView)list.View;
        foreach (var header in headers)
            gridView.Columns.Add(new GridViewColumn { Header = header });

        var editor = new GridColumnsEditor(Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"), "ui-settings.json"));
        var all = editor.GetAllColumns(list);
        return (list, all);
    }

    private static List<string> VisibleHeaders(ListView list)
        => ((GridView)list.View).Columns.Select(c => c.Header?.ToString() ?? "").ToList();

    private static string CreateTempPath()
    {
        var dir = Path.Combine(Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return Path.Combine(dir, "ui-settings.json");
    }

    private static void DeleteTemp(string path)
    {
        try
        {
            var dir = Path.GetDirectoryName(path);
            if (dir != null && Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
            else if (File.Exists(path)) File.Delete(path);
        }
        catch { }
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

        if (error != null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(error).Throw();
    }
}
