using System.IO;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Xml.Linq;
using HyperAI_WPF.ViewModels;
using HyperAI_WPF.Views;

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
            ["Continue Training"] = "ContinueTrainingCommand",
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
    public void DashboardAndLogFilters_BindToViewModelsWithoutCodeBehindHandlers()
    {
        var logs = XDocument.Parse(ReadRepoFile("HyperAI_WPF", "Views", "LogsView.xaml"));
        foreach (var element in logs.Descendants().Where(e => e.Name.LocalName is "CheckBox" or "TextBox"))
        {
            Assert.IsNull(element.Attribute("Checked"), "Log checkboxes should bind, not wire Checked.");
            Assert.IsNull(element.Attribute("Unchecked"), "Log checkboxes should bind, not wire Unchecked.");
            Assert.IsNull(element.Attribute("TextChanged"), "Log filter text should bind, not wire TextChanged.");
        }

        var dashboard = XDocument.Parse(ReadRepoFile("HyperAI_WPF", "Views", "DashboardView.xaml"));
        var correctness = dashboard.Descendants().FirstOrDefault(e =>
            e.Attributes().Any(a => a.Name.LocalName == "Name" && a.Value == "ChkShowCorrectness"));
        Assert.IsNotNull(correctness, "ChkShowCorrectness should exist.");
        Assert.IsNotNull(correctness.Attribute("IsChecked"), "ChkShowCorrectness should bind IsChecked.");
        Assert.IsNull(correctness.Attribute("Checked"), "ChkShowCorrectness should not wire Checked.");
        Assert.IsNull(correctness.Attribute("Unchecked"), "ChkShowCorrectness should not wire Unchecked.");

        var snapshot = dashboard.Descendants().FirstOrDefault(e =>
            e.Attributes().Any(a => a.Name.LocalName == "Name" && a.Value == "SldPredictionSnapshot"));
        Assert.IsNotNull(snapshot, "SldPredictionSnapshot should exist.");
        Assert.IsNotNull(snapshot.Attribute("Value"), "SldPredictionSnapshot should bind Value.");
        Assert.IsNull(snapshot.Attribute("ValueChanged"), "SldPredictionSnapshot should not wire ValueChanged.");
    }

    [TestMethod]
    public void LayerEditorDialog_BindsSchemaAndSelectionsWithoutCodeBehindHandlers()
    {
        var dialog = XDocument.Parse(ReadRepoFile("HyperAI_WPF", "LayerEditorDialog.xaml"));

        var combos = dialog.Descendants().Where(e => e.Name.LocalName == "ComboBox").ToList();
        Assert.AreEqual(3, combos.Count);
        foreach (var combo in combos)
        {
            Assert.IsNotNull(combo.Attribute("ItemsSource"), "Layer editor combos should bind ItemsSource.");
            Assert.IsNotNull(combo.Attribute("SelectedItem"), "Layer editor combos should bind SelectedItem.");
            Assert.IsNull(combo.Attribute("SelectionChanged"), "Layer editor combos should not wire SelectionChanged.");
        }

        var numbers = dialog.Descendants().Where(e => e.Name.LocalName is "NumberBox" or "NumericBox").ToList();
        Assert.AreEqual(4, numbers.Count);
        foreach (var number in numbers)
        {
            Assert.IsNotNull(number.Attribute("Value"), "Layer editor number boxes should bind Value.");
            Assert.IsNull(number.Attribute("TextChanged"), "Layer editor number boxes should not wire TextChanged.");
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
                var btnContinue = (ButtonBase)window.FindName("BtnContinue");
                var btnStop = (ButtonBase)window.FindName("BtnStop");
                Assert.AreSame(vm.RunCommand, btnRun.Command, "BtnRun command");
                Assert.AreSame(vm.ContinueTrainingCommand, btnContinue.Command, "BtnContinue command");
                Assert.AreEqual(Visibility.Collapsed, btnContinue.Visibility,
                    "Continue Training should only appear once a network is trained.");

                vm.HasTrainedNetwork = true;
                window.UpdateLayout();
                Assert.AreEqual(Visibility.Visible, btnContinue.Visibility,
                    "Continue Training should appear when saved weights exist.");

                vm.HasTrainedNetwork = false;
                window.UpdateLayout();
                Assert.AreEqual(Visibility.Collapsed, btnContinue.Visibility,
                    "Continue Training should hide when the trained network is cleared.");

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

    [TestMethod]
    public void NetworkAndHistoryViews_UseCommandsWithoutClickFallbacks()
    {
        var files = new[]
        {
            new[] { "HyperAI_WPF", "Views", "NetworkView.xaml" },
            new[] { "HyperAI_WPF", "Views", "HistoryView.xaml" }
        };

        foreach (var relativeParts in files)
        {
            var root = XDocument.Parse(ReadRepoFile(relativeParts)).Root
                ?? throw new InvalidOperationException($"{relativeParts[^1]} has no root.");
            var commandButtons = root.Descendants()
                .Where(e => e.Name.LocalName == "Button" && e.Attribute("Command") != null)
                .ToList();

            Assert.IsTrue(commandButtons.Count > 0, $"{relativeParts[^1]} should use command-bound buttons.");
            foreach (var button in commandButtons)
            {
                Assert.IsNull(button.Attribute("Click"),
                    $"{relativeParts[^1]} must not wire Click on a command-bound button.");
            }
        }
    }

    [TestMethod]
    public void ChildViews_BindItemsSourcesSelectionsAndDetailsToViewModels()
    {
        RunOnSta(() =>
        {
            var temp = Path.Combine(Path.GetTempPath(), "opencode", Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(temp);
            var previousLocalAppData = Environment.GetEnvironmentVariable("LOCALAPPDATA");
            Environment.SetEnvironmentVariable("LOCALAPPDATA", temp);
            var window = new MainWindow();
            try
            {
                window.Show();
                window.UpdateLayout();
                var vm = (MainWindowViewModel)(window.DataContext ?? throw new AssertFailedException("MainWindow DataContext was not set."));

                var configTabs = (TabControl)(window.FindName("ConfigTabs") ?? throw new AssertFailedException("Missing ConfigTabs."));
                var mainTabs = (TabControl)(window.FindName("MainTabs") ?? throw new AssertFailedException("Missing MainTabs."));
                var network = (NetworkView)(window.FindName("NetworkView") ?? throw new AssertFailedException("Missing NetworkView."));
                var training = (TrainingView)(window.FindName("TrainingView") ?? throw new AssertFailedException("Missing TrainingView."));
                var logs = (LogsView)(window.FindName("LogsView") ?? throw new AssertFailedException("Missing LogsView."));
                var results = (ResultsView)(window.FindName("ResultsView") ?? throw new AssertFailedException("Missing ResultsView."));
                var history = (HistoryView)(window.FindName("HistoryView") ?? throw new AssertFailedException("Missing HistoryView."));
                var test = (TestView)(window.FindName("TestView") ?? throw new AssertFailedException("Missing TestView."));

                SelectTab(configTabs, "Network");
                window.UpdateLayout();
                Assert.AreSame(vm.Network.Layers, network.GridLayersView.ItemsSource);
                Assert.AreEqual(vm.Network.SelectedPreset, network.CmbNetworkPresetView.SelectedItem);
                Assert.AreEqual(vm.Network.NetworkSummary, network.TxtNetworkSummaryView.Text);

                SelectTab(configTabs, "Training");
                window.UpdateLayout();
                Assert.AreSame(vm.TrainingConfiguration.OptimizerOptions, training.CmbOptimizerView.ItemsSource);
                Assert.AreEqual(vm.TrainingConfiguration.Optimizer, training.CmbOptimizerView.SelectedItem);
                Assert.AreSame(vm.TrainingConfiguration.SchedulerOptions, training.CmbSchedulerView.ItemsSource);

                SelectTab(mainTabs, "Logs");
                window.UpdateLayout();
                Assert.AreSame(vm.Logs.VisibleLogs, logs.GridLogsView.ItemsSource);
                Assert.AreEqual(vm.Logs.MinLogLevel, logs.CmbLogLevelView.SelectedItem);

                SelectTab(mainTabs, "Results");
                window.UpdateLayout();
                vm.Results.ResultText = "result text";
                Assert.AreEqual("result text", results.TxtResultView.Text);

                SelectTab(mainTabs, "History");
                window.UpdateLayout();
                Assert.AreSame(vm.History.History, history.GridHistoryView.ItemsSource);

                SelectTab(mainTabs, "Test");
                window.UpdateLayout();
                Assert.AreSame(vm.Test.Datasets, test.CmbTestDatasetView.ItemsSource);
                Assert.AreEqual(vm.Test.SelectedDataset, test.CmbTestDatasetView.SelectedItem);
                Assert.AreSame(vm.Test.EvaluateCommand, test.BtnEvaluateView.Command);
                vm.Test.SetStatus("test status");
                Assert.AreEqual("test status", test.TxtTestStatusView.Text);
                Assert.IsNotNull(test.PlotActualView);
                Assert.IsNotNull(test.PlotPredictedView);
                Assert.IsNotNull(test.PlotConfusionView);
                Assert.IsNotNull(test.PlotPerClassView);
            }
            finally
            {
                window.Close();
                Environment.SetEnvironmentVariable("LOCALAPPDATA", previousLocalAppData);
                try { Directory.Delete(temp, recursive: true); } catch { }
            }
        });
    }

    private static void SelectTab(TabControl tabs, string header)
    {
        tabs.SelectedItem = tabs.Items.OfType<TabItem>().First(item => item.Header?.ToString() == header);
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
