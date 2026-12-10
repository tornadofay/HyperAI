using System.IO;
using System.Threading;
using System.Windows;
using System.Windows.Controls.Primitives;
using System.Xml.Linq;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class MainWindowCommandXamlTests
{
    [TestMethod]
    public void MainWindowXaml_MainWindowClickEventsReplacedWithCommands()
    {
        var root = XDocument.Parse(ReadRepoFile("HyperAI_WPF", "MainWindow.xaml")).Root
            ?? throw new InvalidOperationException("MainWindow XAML has no root.");

        Assert.IsFalse(root.Descendants().Any(e => e.Attribute("Click") != null), "MainWindow should not wire Click events.");

        var required = new Dictionary<string, string>
        {
            ["Start Training"] = "RunCommand",
            ["Stop"] = "StopCommand",
            ["Save Config"] = "SaveConfigCommand",
            ["Load Config"] = "LoadConfigCommand",
            ["Export Result"] = "ExportResultCommand",
            ["Reset Defaults"] = "ResetDefaultsCommand",
            ["Clear Charts"] = "ClearChartCommand"
        };

        var buttons = root.Descendants().Where(e => e.Name.LocalName == "Button").ToList();
        foreach (var (content, command) in required)
        {
            var button = buttons.FirstOrDefault(e => e.Attribute("Content")?.Value == content)
                ?? throw new AssertFailedException($"Missing button {content}.");
            Assert.AreEqual($"{{Binding {command}}}", button.Attribute("Command")?.Value, $"Button {content} should bind {command}.");
            Assert.IsNull(button.Attribute("Click"), $"Button {content} should not wire Click.");
        }
    }

    [TestMethod]
    public void LogsView_ClearButtonsUseCommandsWhenPresent()
    {
        var logs = XDocument.Parse(ReadRepoFile("HyperAI_WPF", "Views", "LogsView.xaml"));

        var clearButtons = logs.Descendants()
            .Where(e => e.Name.LocalName == "Button")
            .Where(e => e.Attribute("Content")?.Value.Contains("Clear", StringComparison.OrdinalIgnoreCase) == true)
            .ToList();

        foreach (var button in clearButtons)
        {
            Assert.IsNotNull(button.Attribute("Command"), "Clear buttons in LogsView should use Command.");
            Assert.IsNull(button.Attribute("Click"), "Clear buttons in LogsView should not wire Click.");
        }
    }

    [TestMethod]
    public void ChildViews_InheritMainWindowDataContextAndCommands()
    {
        RunOnSta(() =>
        {
            var window = new MainWindow();
            try
            {
                var vm = window.DataContext as MainWindowViewModel
                    ?? throw new AssertFailedException("MainWindow DataContext was not MainWindowViewModel.");
                window.Show();
                window.UpdateLayout();

                var btnRun = (ButtonBase)window.FindName("BtnRun");
                var btnStop = (ButtonBase)window.FindName("BtnStop");
                Assert.AreSame(vm.RunCommand, btnRun.Command, "BtnRun command");
                Assert.AreSame(vm.StopCommand, btnStop.Command, "BtnStop command");

                var expected = new Dictionary<string, object>
                {
                    ["DatasetView"] = vm.Dataset,
                    ["NetworkView"] = vm.Network,
                    ["TrainingView"] = vm.TrainingConfiguration,
                    ["AdvancedView"] = vm.TrainingConfiguration, // shares config surface; may be null in old designs
                    ["DashboardView"] = vm.Progress,
                    ["LogsView"] = vm.Logs,
                    ["ResultsView"] = vm.Results,
                    ["HistoryView"] = vm.History
                };

                foreach (var (name, expectedDc) in expected)
                {
                    var child = (FrameworkElement)(window.FindName(name) ?? throw new AssertFailedException($"Missing {name}."));
                    Assert.IsNotNull(child.DataContext, $"{name} should have DataContext.");
                    // Accept specific VM DataContext (refactor target) or inherited MainWindowViewModel (legacy).
                    Assert.IsTrue(ReferenceEquals(child.DataContext, expectedDc) || ReferenceEquals(child.DataContext, vm),
                        $"{name} DataContext should be its view model or MainWindowViewModel.");
                }
            }
            finally
            {
                window.Close();
            }
        });
    }

    private static string ReadRepoFile(params string[] relativeParts)
    {
        var root = FindRepoRoot();
        return File.ReadAllText(Path.Combine([root, .. relativeParts]));
    }

    private static string FindRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "HyperAI.sln"))) return dir.FullName;
            dir = dir.Parent;
        }

        throw new InvalidOperationException("Repository root not found.");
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

        if (error != null) throw error;
    }
}
