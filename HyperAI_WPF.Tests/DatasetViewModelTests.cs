using HyperAI_WPF.ViewModels;
using HyperMath.src.Core.Tensor;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class DatasetViewModelTests
{
    [TestMethod]
    public void BuiltInDatasets_MatchMainWindowChoicesAndDefaults()
    {
        var vm = new DatasetViewModel();

        CollectionAssert.AreEqual(
            new[]
            {
                "XOR", "Noisy XOR", "Spiral", "Circles", "Moons", "Gaussian Blobs", "Concentric Rings", "Checkerboard", "Pinwheel",
                "Tiny Stripes (8x8, Conv2D)", "Tiny Squares (8x8, Conv2D)", "Custom (CSV)", "Custom (Drawn)"
            },
            vm.Datasets.ToList());
        CollectionAssert.AreEqual(new[] { "Easy", "Medium", "Hard" }, vm.Difficulties.ToList());
        Assert.AreEqual("Spiral", vm.SelectedDataset);
        Assert.AreEqual("Medium", vm.Difficulty);
        Assert.AreEqual(1000, vm.SpiralSamples);
        Assert.AreEqual(3, vm.SpiralClasses);
        Assert.AreEqual(42, vm.SpiralSeed);
        Assert.AreEqual(0.2f, vm.ValidationSplit);
        Assert.AreEqual("", vm.CustomPath);
        Assert.IsFalse(vm.SuppressPreview);
    }

    [TestMethod]
    public void DrawCustomDatasetCommand_InvokesRequestHandler()
    {
        var vm = new DatasetViewModel();
        int calls = 0;
        vm.DrawCustomDatasetRequested = () => calls++;

        vm.DrawCustomDatasetCommand.Execute(null);

        Assert.AreEqual(1, calls);
    }

    [TestMethod]
    public void CreateDefaults_UsesPresetFactory()
    {
        var vm = new DatasetViewModel();

        var defaults = vm.CreateDefaults("Spiral", currentClasses: 2, currentSamples: 100);

        Assert.AreEqual(3000, defaults.BatchSize);
        Assert.AreEqual(200, defaults.Epochs);
        Assert.AreEqual(3, defaults.SpiralClasses);
        Assert.IsTrue(defaults.ClassesEnabled);
    }

    [TestMethod]
    public void CanRenderScatterPreview_RequiresRank2WithAtLeastOneFeature()
    {
        Assert.IsTrue(DatasetViewModel.CanRenderScatterPreview(new Tensor<float>(4, 1)));
        Assert.IsTrue(DatasetViewModel.CanRenderScatterPreview(new Tensor<float>(4, 2)));
        Assert.IsFalse(DatasetViewModel.CanRenderScatterPreview(new Tensor<float>(4, 0)));
        Assert.IsFalse(DatasetViewModel.CanRenderScatterPreview(new Tensor<float>(new[] { 4, 1, 8, 8 })));
    }

    [TestMethod]
    public void CanRenderScatterPreview_Rank1AndImageRank4_ReturnFalse()
    {
        Assert.IsFalse(DatasetViewModel.CanRenderScatterPreview(new Tensor<float>(4)));
        Assert.IsFalse(DatasetViewModel.CanRenderScatterPreview(new Tensor<float>(new[] { 4, 1, 8, 8 })));
    }

    [TestMethod]
    public void BuildScatterPreview_OneFeature_RendersWithYZeroAndArgMaxLabels()
    {
        var data = new Tensor<float>(4, 1);
        var labels = new Tensor<float>(4, 3);
        for (int i = 0; i < 4; i++)
        {
            data[i, 0] = i + 0.5f;
            labels[i, i % 3] = 1;
        }

        var points = DatasetViewModel.BuildScatterPreview(data, labels);

        Assert.AreEqual(4, points.Count);
        for (int i = 0; i < points.Count; i++)
        {
            Assert.AreEqual(i + 0.5, points[i].x, 1e-9);
            Assert.AreEqual(0.0, points[i].y);
            Assert.AreEqual(i % 3, points[i].label);
        }
    }

    [TestMethod]
    public void BuildScatterPreview_SingleColumnBinaryLabels_KeepBothClasses()
    {
        var data = new Tensor<float>(4, 2);
        var labels = new Tensor<float>(4, 1);
        for (int i = 0; i < 4; i++)
        {
            data[i, 0] = i;
            data[i, 1] = -i;
            labels[i, 0] = i % 2;
        }

        var points = DatasetViewModel.BuildScatterPreview(data, labels);

        Assert.AreEqual(4, points.Count);
        CollectionAssert.AreEqual(new[] { 0, 1, 0, 1 }, points.Select(p => p.label).ToList());
        Assert.AreEqual(1, DatasetViewModel.LabelForRow(labels, 1));
        Assert.AreEqual(0, DatasetViewModel.LabelForRow(labels, 2));
    }

    [TestMethod]
    public void BuildScatterPreview_TwoFeatures_UsesFirstTwoColumnsAndIgnoresRemaining()
    {
        var data = new Tensor<float>(3, 4);
        var labels = new Tensor<float>(3, 2);
        for (int i = 0; i < 3; i++)
        {
            data[i, 0] = i;
            data[i, 1] = i + 10;
            data[i, 2] = 999;
            data[i, 3] = 999;
            labels[i, i % 2] = 1;
        }

        var points = DatasetViewModel.BuildScatterPreview(data, labels);

        Assert.AreEqual(3, points.Count);
        Assert.AreEqual((0.0, 10.0, 0), points[0]);
        Assert.AreEqual((1.0, 11.0, 1), points[1]);
        Assert.AreEqual((2.0, 12.0, 0), points[2]);
    }

    [TestMethod]
    public void BuildScatterPreview_SamplingUsesOriginalStepCalculation()
    {
        var data = new Tensor<float>(5, 2);
        var labels = new Tensor<float>(5, 2);
        for (int i = 0; i < 5; i++)
        {
            data[i, 0] = i;
            data[i, 1] = i * 2;
            labels[i, i % 2] = 1;
        }

        var points = DatasetViewModel.BuildScatterPreview(data, labels, maxPoints: 2);

        // n=min(rows,maxPoints)=2; step=max(1,rows/n)=2; original emits indices 0,2,4.
        CollectionAssert.AreEqual(new double[] { 0, 2, 4 }, points.Select(p => p.x).ToList());
    }

    [TestMethod]
    public void BuildScatterPreview_DefaultMaxPointsSamplesLargeDatasets()
    {
        var data = new Tensor<float>(4000, 2);
        var labels = new Tensor<float>(4000, 2);
        for (int i = 0; i < 4000; i++)
        {
            data[i, 0] = i;
            data[i, 1] = i;
            labels[i, i % 2] = 1;
        }

        var points = DatasetViewModel.BuildScatterPreview(data, labels);

        Assert.AreEqual(2000, points.Count);
        Assert.AreEqual(0.0, points[0].x);
        Assert.AreEqual(3998.0, points[^1].x);
    }

    [TestMethod]
    public void BuildScatterPreview_ClampsInvalidMaxPointsToOne()
    {
        var data = new Tensor<float>(3, 1);
        var labels = new Tensor<float>(3, 1);
        for (int i = 0; i < 3; i++) { data[i, 0] = i; labels[i, 0] = 1; }

        var points = DatasetViewModel.BuildScatterPreview(data, labels, maxPoints: 0);

        Assert.IsTrue(points.Count > 0);
    }

    [TestMethod]
    public void BuildScatterPreview_EmptyOrUnsupportedReturnsEmpty()
    {
        Assert.AreEqual(0, DatasetViewModel.BuildScatterPreview(new Tensor<float>(0, 2), new Tensor<float>(0, 2)).Count);
        Assert.AreEqual(0, DatasetViewModel.BuildScatterPreview(new Tensor<float>(4), new Tensor<float>(4, 2)).Count);
        Assert.AreEqual(0, DatasetViewModel.BuildScatterPreview(new Tensor<float>(new[] { 4, 1, 8, 8 }), new Tensor<float>(4, 2)).Count);
    }

    [TestMethod]
    public void ArgMaxLabel_ReturnsFirstMaximumAndHighestScoringClass()
    {
        var labels = new Tensor<float>(3, 4);
        labels[0, 0] = 0.5f; labels[0, 1] = 0.5f; labels[0, 2] = 0.4f;
        labels[1, 2] = -1; labels[1, 3] = 1;
        labels[2, 0] = 0.1f; labels[2, 1] = 0.2f; labels[2, 2] = 0.3f; labels[2, 3] = 0.3f;

        Assert.AreEqual(0, DatasetViewModel.ArgMaxLabel(labels, 0));
        Assert.AreEqual(3, DatasetViewModel.ArgMaxLabel(labels, 1));
        Assert.AreEqual(2, DatasetViewModel.ArgMaxLabel(labels, 2));
    }
}
