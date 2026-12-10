using System.Runtime.ExceptionServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using HyperAI_WPF.Models;
using HyperAI_WPF.Views;

namespace HyperAI_WPF.Tests;

[TestClass]
[DoNotParallelize]
public sealed class NetworkViewTests
{
    [TestMethod]
    public void NetworkView_PreservesOriginalPresetAndBuilderControls()
    {
        RunOnSta(() =>
        {
            var view = new NetworkView();

            Assert.IsNotNull(view.CmbNetworkPresetView);
            Assert.AreEqual("Recommended (Auto)", view.CmbNetworkPresetView.SelectedItem?.ToString() ?? "Recommended (Auto)");
            Assert.AreEqual("Presets auto-adjust to the selected dataset (input/output/classes). Choose one to experiment quickly.", view.TxtPresetHintView.Text);
            Assert.IsNotNull(view.GridLayersView);
            Assert.AreEqual(220.0, view.GridLayersView.Height);
            Assert.AreEqual(1.0, view.GridLayersView.BorderThickness.Left);
            Assert.AreEqual(System.Windows.Media.Color.FromRgb(0xD9, 0xDE, 0xE5), (view.GridLayersView.BorderBrush as System.Windows.Media.SolidColorBrush)?.Color);
            Assert.AreEqual(System.Windows.Controls.SelectionMode.Single, view.GridLayersView.SelectionMode);
            Assert.AreEqual("", view.TxtLayerValidationView.Text);
            Assert.AreEqual("Network: (not configured)", view.TxtNetworkSummaryView.Text); // replaced by NetworkViewModel once MainWindow initializes it
            Assert.AreEqual("Consolas", view.TxtNetworkSummaryView.FontFamily.Source);
            Assert.IsTrue(view.TxtNetworkSummaryView.TextWrapping == TextWrapping.Wrap);
        });
    }

    [TestMethod]
    public void NetworkView_PreservesOriginalColumnsButtonsAndText()
    {
        RunOnSta(() =>
        {
            var view = new NetworkView();
            var gridView = view.GridLayersView.View as GridView;
            Assert.IsNotNull(gridView);

            var expectedColumns = new (string Header, string Binding, double Width)[]
            {
                ("Layer", "Type", 90),
                ("In", "InputSize", 60),
                ("Out", "OutputSize", 60),
                ("Activation", "Activation", 110),
                ("Initializer", "Initializer", 90),
                ("Params", "ParamSummary", 180)
            };

            Assert.AreEqual(expectedColumns.Length, gridView.Columns.Count);
            for (int i = 0; i < expectedColumns.Length; i++)
            {
                var col = gridView.Columns[i];
                Assert.AreEqual(expectedColumns[i].Header, col.Header?.ToString());
                Assert.AreEqual(expectedColumns[i].Width, col.Width);
                var binding = col.DisplayMemberBinding as Binding;
                Assert.IsNotNull(binding);
                Assert.AreEqual(expectedColumns[i].Binding, binding.Path.Path);
            }

            var groups = FindLogicalChildren<GroupBox>(view).Select(g => g.Header?.ToString()).ToList();
            CollectionAssert.Contains(groups, "Preset networks");
            CollectionAssert.Contains(groups, "Network builder");
            var texts = FindLogicalChildren<TextBlock>(view).Select(t => t.Text).ToList();
            CollectionAssert.Contains(texts, "Build your network by adding or editing layers. Dense layers auto-adjust sizes; BatchNorm features follow the previous output.");
        });
    }

    [TestMethod]
    public void NetworkView_OriginalButtonsArePresent()
    {
        RunOnSta(() =>
        {
            var view = new NetworkView();
            var names = FindNamedElements(view, "Apply Preset", "Add Layer", "Edit Selected", "Remove", "Move Up", "Move Down")
                .Select(GetContent)
                .ToList();

            CollectionAssert.Contains(names, "Apply Preset");
            CollectionAssert.Contains(names, "Add Layer");
            CollectionAssert.Contains(names, "Edit Selected");
            CollectionAssert.Contains(names, "Remove");
            CollectionAssert.Contains(names, "Move Up");
            CollectionAssert.Contains(names, "Move Down");
        });
    }

    [TestMethod]
    public void NetworkPreset_Changed_ForwardsToMainWindow()
    {
        RunOnSta(() =>
        {
            using var temporary = new TemporaryLocalAppData();
            var window = new HyperAI_WPF.MainWindow();
            try
            {
                window.Show();
                var view = (NetworkView)(window.FindName("NetworkView") ?? throw new InvalidOperationException("NetworkView not found."));
                view.CmbNetworkPresetView.SelectedItem = "MLP Small (fast)";

                StringAssert.Contains(view.TxtPresetHintView.Text, "Small 2-layer MLP");
            }
            finally { window.Close(); }
        });
    }

    [TestMethod]
    public void RemoveLayer_Click_ForwardsToMainWindowAndRemovesSelectedLayer()
    {
        RunOnSta(() =>
        {
            using var temporary = new TemporaryLocalAppData();
            var window = new HyperAI_WPF.MainWindow();
            try
            {
                window.Show();
                var view = (NetworkView)(window.FindName("NetworkView") ?? throw new InvalidOperationException("NetworkView not found."));
                var layers = (System.Collections.ObjectModel.ObservableCollection<LayerRow>)window.Layers;
                int count = layers.Count;
                view.GridLayersView.SelectedIndex = 0;

                var removeButton = FindNamedElements(view, "Remove").Single();
                RaiseClick(removeButton);

                Assert.AreEqual(count - 1, layers.Count);
            }
            finally { window.Close(); }
        });
    }

    private static IEnumerable<FrameworkElement> FindNamedElements(DependencyObject root, params string[] names)
    {
        var wanted = new HashSet<string>(names, StringComparer.Ordinal);
        foreach (var element in FindLogicalChildren<FrameworkElement>(root))
        {
            var content = GetContent(element);
            if (wanted.Contains(content)) yield return element;
        }
    }

    private static string GetContent(FrameworkElement element)
        => element.GetType().GetProperty("Content")?.GetValue(element)?.ToString() ?? "";

    private static void RaiseClick(FrameworkElement element)
    {
        var clickEvent = element.GetType().GetField("ClickEvent", System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.FlattenHierarchy)?.GetValue(null) as RoutedEvent
            ?? Button.ClickEvent;
        element.RaiseEvent(new RoutedEventArgs(clickEvent, element));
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
