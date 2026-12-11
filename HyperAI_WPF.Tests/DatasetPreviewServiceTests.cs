using System.IO;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class DatasetPreviewServiceTests
{
    [TestMethod]
    public void Build_SyntheticDataset_ReturnsPointsAndInfo()
    {
        var service = new DatasetPreviewService();

        var preview = service.Build(new UiRunConfig
        {
            Dataset = "Spiral",
            SpiralSamples = 50,
            SpiralClasses = 3,
            SpiralSeed = 42
        });

        Assert.IsTrue(preview.Points.Count > 0);
        Assert.IsTrue(preview.Points.Count <= 2000);
        StringAssert.StartsWith(preview.Info, "Showing ");
        StringAssert.Contains(preview.Info, "Spiral");
    }

    [TestMethod]
    public void Build_ImageDataset_ReturnsExplanationWithoutPoints()
    {
        var service = new DatasetPreviewService();

        var preview = service.Build(new UiRunConfig
        {
            Dataset = "Tiny Stripes (8x8, Conv2D)",
            SpiralSamples = 200,
            SpiralSeed = 42
        });

        Assert.AreEqual(0, preview.Points.Count);
        StringAssert.Contains(preview.Info, "Scatter preview is available for 2D feature datasets");
    }

    [TestMethod]
    public void Build_CustomCsvWithMissingPath_ReturnsFailureInfo()
    {
        var service = new DatasetPreviewService();

        var preview = service.Build(new UiRunConfig
        {
            Dataset = "Custom (CSV)",
            CustomPath = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".csv")
        });

        Assert.AreEqual(0, preview.Points.Count);
        StringAssert.StartsWith(preview.Info, "Preview failed:");
    }
}
