using System.IO;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.Tests;

[TestClass]
[DoNotParallelize]
public sealed class DrawnDatasetTests
{
    [TestMethod]
    public void BuildDrawn_UsesSavedPointsForTrainAndValidationSplits()
    {
        var temp = CreateTempDirectory();
        var previousLocalAppData = Environment.GetEnvironmentVariable("LOCALAPPDATA");
        Environment.SetEnvironmentVariable("LOCALAPPDATA", temp);
        try
        {
            DrawnDatasetStore.Save(CreatePoints());
            var config = new UiRunConfig { Dataset = "Custom (Drawn)", SpiralSeed = 7, ValidationSplit = 0.2f };

            var bundle = DatasetFactory.Build(config);

            Assert.AreEqual("Custom (Drawn)", bundle.Name);
            Assert.IsTrue(bundle.IsBinaryXor);
            Assert.AreEqual(10, bundle.TrainData.Shape[0] + bundle.ValData.Shape[0]);
            Assert.AreEqual(2, bundle.TrainData.Shape[1]);
            Assert.AreEqual(1, bundle.TrainLabels.Shape[1]);
            Assert.AreEqual(2, bundle.ValData.Shape[0]);
            Assert.AreEqual(8, bundle.TrainData.Shape[0]);
            Assert.AreEqual(1, bundle.ValLabels.Shape[1]);
            AssertValuesInRange(bundle.TrainData);
            AssertValuesInRange(bundle.ValData);
            StringAssert.Contains(bundle.Details, "classes=2");
        }
        finally
        {
            DrawnDatasetStore.Clear();
            Environment.SetEnvironmentVariable("LOCALAPPDATA", previousLocalAppData);
            DeleteTempDirectory(temp);
        }
    }

    [TestMethod]
    public void DatasetPreview_ShowsDrawnPoints()
    {
        var temp = CreateTempDirectory();
        var previousLocalAppData = Environment.GetEnvironmentVariable("LOCALAPPDATA");
        Environment.SetEnvironmentVariable("LOCALAPPDATA", temp);
        try
        {
            DrawnDatasetStore.Save(CreatePoints());
            var config = new UiRunConfig { Dataset = "Custom (Drawn)", SpiralSeed = 7, ValidationSplit = 0.2f };

            var preview = new DatasetPreviewService().Build(config);

            StringAssert.Contains(preview.Info, "Custom (Drawn)");
            Assert.IsTrue(preview.Points.Count > 0);
            CollectionAssert.AreEquivalent(new[] { 0, 1 }, preview.Points.Select(p => p.label).Distinct().ToArray(),
                "Binary drawn points must keep their class in the preview.");
        }
        finally
        {
            DrawnDatasetStore.Clear();
            Environment.SetEnvironmentVariable("LOCALAPPDATA", previousLocalAppData);
            DeleteTempDirectory(temp);
        }
    }

    [TestMethod]
    public void BuildDrawn_ThreeClasses_UsesOneHotLabelsAndKeepsEveryClass()
    {
        var temp = CreateTempDirectory();
        var previousLocalAppData = Environment.GetEnvironmentVariable("LOCALAPPDATA");
        Environment.SetEnvironmentVariable("LOCALAPPDATA", temp);
        try
        {
            DrawnDatasetStore.Save(CreateThreeClassPoints());
            var config = new UiRunConfig { Dataset = "Custom (Drawn)", SpiralSeed = 7, ValidationSplit = 0.2f };

            var bundle = DatasetFactory.Build(config);
            var preview = new DatasetPreviewService().Build(config);

            Assert.IsFalse(bundle.IsBinaryXor);
            Assert.AreEqual(3, bundle.TrainLabels.Shape[1]);
            Assert.AreEqual(3, bundle.ValLabels.Shape[1]);
            StringAssert.Contains(bundle.Details, "classes=3");
            AssertOneHotRows(bundle.TrainLabels);
            AssertOneHotRows(bundle.ValLabels);
            CollectionAssert.AreEquivalent(new[] { 0, 1, 2 }, preview.Points.Select(p => p.label).Distinct().ToArray(),
                "A three-class drawn dataset must show all three classes in the preview.");
        }
        finally
        {
            DrawnDatasetStore.Clear();
            Environment.SetEnvironmentVariable("LOCALAPPDATA", previousLocalAppData);
            DeleteTempDirectory(temp);
        }
    }

    [TestMethod]
    public void BuildDrawn_WithoutSavedPoints_ThrowsClearError()
    {
        var temp = CreateTempDirectory();
        var previousLocalAppData = Environment.GetEnvironmentVariable("LOCALAPPDATA");
        Environment.SetEnvironmentVariable("LOCALAPPDATA", temp);
        try
        {
            DrawnDatasetStore.Clear();

            try
            {
                DatasetFactory.Build(new UiRunConfig { Dataset = "Custom (Drawn)" });
                Assert.Fail("Expected an InvalidOperationException for an empty drawn dataset.");
            }
            catch (InvalidOperationException ex)
            {
                StringAssert.Contains(ex.Message, "drawn dataset");
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("LOCALAPPDATA", previousLocalAppData);
            DeleteTempDirectory(temp);
        }
    }

    private static List<DrawnPoint> CreatePoints()
    {
        var points = new List<DrawnPoint>();
        for (int i = 0; i < 5; i++)
        {
            points.Add(new DrawnPoint(-0.8 + i * 0.05, 0.6 - i * 0.04, 0));
            points.Add(new DrawnPoint(0.3 + i * 0.05, -0.6 + i * 0.04, 1));
        }
        return points;
    }

    private static List<DrawnPoint> CreateThreeClassPoints()
    {
        var points = new List<DrawnPoint>();
        for (int i = 0; i < 5; i++)
        {
            points.Add(new DrawnPoint(-0.8 + i * 0.04, 0.6 - i * 0.03, 0));
            points.Add(new DrawnPoint(0.1 + i * 0.04, 0.7 - i * 0.04, 1));
            points.Add(new DrawnPoint(0.5 + i * 0.04, -0.7 + i * 0.04, 2));
        }
        return points;
    }

    private static void AssertOneHotRows(HyperMath.src.Core.Tensor.Tensor<float> labels)
    {
        for (int i = 0; i < labels.Shape[0]; i++)
        {
            int ones = 0;
            for (int j = 0; j < labels.Shape[1]; j++)
            {
                Assert.IsTrue(labels[i, j] is 0f or 1f);
                if (labels[i, j] == 1f) ones++;
            }
            Assert.AreEqual(1, ones, "Multiclass labels must be one-hot rows.");
        }
    }

    private static void AssertValuesInRange(HyperMath.src.Core.Tensor.Tensor<float> data)
    {
        for (int i = 0; i < data.Shape[0]; i++)
        {
            for (int j = 0; j < data.Shape[1]; j++)
            {
                Assert.IsTrue(data[i, j] is >= -1f and <= 1f);
            }
        }
    }

    private static string CreateTempDirectory()
    {
        var path = Path.Combine(Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    private static void DeleteTempDirectory(string path)
    {
        try { Directory.Delete(path, recursive: true); } catch { }
    }
}
