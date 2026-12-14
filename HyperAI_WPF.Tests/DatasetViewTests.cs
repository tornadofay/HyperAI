using System.Runtime.ExceptionServices;
using System.Windows;
using System.Windows.Controls;
using HyperAI_WPF.Views;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class DatasetViewTests
{
    [TestMethod]
    public void DatasetView_PreservesOriginalDatasetSourceFieldsAndDefaults()
    {
        RunOnSta(() =>
        {
            var view = new DatasetView();

            Assert.IsNotNull(view.CmbDatasetView);
            Assert.AreEqual(2.0, view.TxtSpiralClassesView.Minimum);
            Assert.AreEqual(3.0, view.TxtSpiralClassesView.Value);
            Assert.AreEqual(1.0, view.TxtSpiralClassesView.SmallChange);
            Assert.AreEqual(10.0, view.TxtSpiralSamplesView.Minimum);
            Assert.AreEqual(1000.0, view.TxtSpiralSamplesView.Value);
            Assert.AreEqual(50.0, view.TxtSpiralSamplesView.SmallChange);
            Assert.AreEqual(42.0, view.TxtSeedView.Value);
            Assert.AreEqual(1.0, view.TxtSeedView.SmallChange);
            Assert.AreEqual(0.2, view.TxtValidationSplitView.Value ?? 0, 1e-9);
            Assert.AreEqual(0.05, view.TxtValidationSplitView.Minimum, 1e-9);
            Assert.AreEqual(0.95, view.TxtValidationSplitView.Maximum, 1e-9);
            Assert.AreEqual(0.05, view.TxtValidationSplitView.SmallChange, 1e-9);
            Assert.AreEqual("", view.TxtCustomPathView.Text);
            Assert.IsNotNull(view.CmbDifficultyView);
        });
    }

    [TestMethod]
    public void DatasetView_PreservesOriginalLabelsCsvAndTipContent()
    {
        RunOnSta(() =>
        {
            var view = new DatasetView();
            var texts = FindLogicalChildren<TextBlock>(view).Select(t => t.Text).ToList();

            CollectionAssert.Contains(texts, "Dataset");
            CollectionAssert.Contains(texts, "Difficulty (synthetic)");
            CollectionAssert.Contains(texts, "Classes");
            CollectionAssert.Contains(texts, "Samples / class");
            CollectionAssert.Contains(texts, "Random seed");
            CollectionAssert.Contains(texts, "Validation split");
            CollectionAssert.Contains(texts, "Custom CSV path");
            CollectionAssert.Contains(texts, "Custom drawn dataset");
            CollectionAssert.Contains(texts, "Difficulty applies to synthetic datasets. Custom CSV uses the validation split and expects numeric features with the label in the last column. Custom (Drawn) uses the saved points from the drawing window and supports two or three classes.");
            CollectionAssert.Contains(texts, "Choose a dataset, then go to the Network tab to pick a preset (auto-adjusts to dataset inputs/outputs) and train from the top Run & Manage bar.");
        });
    }

    [TestMethod]
    public void DatasetView_HasBrowseButtonAndScrollViewerAndGroups()
    {
        RunOnSta(() =>
        {
            var view = new DatasetView { DataContext = new HyperAI_WPF.ViewModels.DatasetViewModel() };
            var window = new Window { Content = view, Width = 800, Height = 600 };
            window.Show();
            try
            {
                var buttons = FindLogicalChildren<Button>(view).ToList();
                var browse = buttons.SingleOrDefault(b => b.Content?.ToString() == "Browse...");

                Assert.IsNotNull(browse);
                Assert.AreEqual(10.0, browse.Padding.Left);
                Assert.AreEqual(10.0, browse.Padding.Right);
                Assert.AreEqual(2.0, browse.Padding.Top);
                Assert.AreEqual(2.0, browse.Padding.Bottom);
                Assert.AreEqual(8.0, browse.Margin.Left);
                var draw = buttons.SingleOrDefault(b => b.Content?.ToString() == "Draw Custom Dataset...");
                Assert.IsNotNull(draw);
                Assert.IsNotNull(draw.Command, "The draw button should use the view model command.");
                Assert.IsNotNull(view.Content as ScrollViewer);
                var groups = FindLogicalChildren<GroupBox>(view).Select(g => g.Header?.ToString()).ToList();
                CollectionAssert.Contains(groups, "Dataset source");
                CollectionAssert.Contains(groups, "Quick tip");
            }
            finally { window.Close(); }
        });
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
