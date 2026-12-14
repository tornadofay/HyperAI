using System.IO;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class TestDatasetCatalogTests
{
    [TestMethod]
    public void NetworkClassCount_TreatsSingleOutputAsBinary()
    {
        Assert.AreEqual(2, TestDatasetCatalog.NetworkClassCount(BinaryConfig()));
        Assert.AreEqual(3, TestDatasetCatalog.NetworkClassCount(TernaryConfig()));
    }

    [TestMethod]
    public void ResolveClassCount_MatchesDatasetAndNetwork()
    {
        var network = TernaryConfig();

        Assert.AreEqual(3, TestDatasetCatalog.ResolveClassCount("Spiral", network));
        Assert.AreEqual(3, TestDatasetCatalog.ResolveClassCount("Gaussian Blobs", network));
        Assert.AreEqual(3, TestDatasetCatalog.ResolveClassCount("Pinwheel", network));
        Assert.AreEqual(2, TestDatasetCatalog.ResolveClassCount("XOR", network));
    }

    [TestMethod]
    public void Validate_RejectsFixedTwoClassDatasetForThreeClassNetwork()
    {
        var issue = TestDatasetCatalog.Validate("Moons", TernaryConfig());

        Assert.IsNotNull(issue);
        StringAssert.Contains(issue, "Moons");
        StringAssert.Contains(issue, "outputs 3");
    }

    [TestMethod]
    public void Validate_RejectsBinaryNetworkForPinwheel()
    {
        var issue = TestDatasetCatalog.Validate("Pinwheel", BinaryConfig());

        Assert.IsNotNull(issue);
        StringAssert.Contains(issue, "Pinwheel");
        StringAssert.Contains(issue, "at least 3 classes");
    }

    [TestMethod]
    public void CreateTestConfig_OverridesDatasetAndKeepsNetwork()
    {
        var network = TernaryConfig();

        var config = TestDatasetCatalog.CreateTestConfig(network, "Spiral", 321, 7, "Hard", "");

        Assert.AreEqual("Spiral", config.Dataset);
        Assert.AreEqual(3, config.SpiralClasses);
        Assert.AreEqual(321, config.SpiralSamples);
        Assert.AreEqual(7, config.SpiralSeed);
        Assert.AreEqual("Hard", config.Difficulty);
        Assert.AreEqual("CategoricalCrossEntropy", config.Loss);
        Assert.AreEqual(network.Layers.Count, config.Layers.Count);
        Assert.AreNotSame(network.Layers[0], config.Layers[0]);
        Assert.AreEqual("Spiral", network.Dataset, "The current network config must not be mutated.");
    }

    [TestMethod]
    public void Validate_DrawnDataset_RequiresSavedPointsAndMatchingClasses()
    {
        var temp = Path.Combine(Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
        var previousLocalAppData = Environment.GetEnvironmentVariable("LOCALAPPDATA");
        Directory.CreateDirectory(temp);
        Environment.SetEnvironmentVariable("LOCALAPPDATA", temp);
        try
        {
            DrawnDatasetStore.Clear();
            StringAssert.Contains(TestDatasetCatalog.Validate(DrawnDatasetStore.DatasetName, BinaryConfig()), "empty");

            DrawnDatasetStore.Save([new DrawnPoint(-0.5, 0.5, 0), new DrawnPoint(0.5, -0.5, 1)]);
            Assert.IsNull(TestDatasetCatalog.Validate(DrawnDatasetStore.DatasetName, BinaryConfig()));

            DrawnDatasetStore.Save(
            [
                new DrawnPoint(-0.5, 0.5, 0),
                new DrawnPoint(0.5, -0.5, 1),
                new DrawnPoint(0.0, 0.5, 2)
            ]);
            StringAssert.Contains(TestDatasetCatalog.Validate(DrawnDatasetStore.DatasetName, BinaryConfig()), "3 classes");
        }
        finally
        {
            DrawnDatasetStore.Clear();
            Environment.SetEnvironmentVariable("LOCALAPPDATA", previousLocalAppData);
            try { Directory.Delete(temp, recursive: true); } catch { }
        }
    }

    private static UiRunConfig BinaryConfig() => new()
    {
        Loss = "BinaryCrossEntropy",
        Layers =
        [
            new LayerRow("Dense", 2, 8, "Tanh", "Xavier"),
            new LayerRow("Dense", 8, 1, "Sigmoid", "Xavier")
        ]
    };

    private static UiRunConfig TernaryConfig() => new()
    {
        Loss = "CategoricalCrossEntropy",
        Layers =
        [
            new LayerRow("Dense", 2, 16, "Tanh", "Xavier"),
            new LayerRow("Dense", 16, 3, "Identity", "Xavier")
        ]
    };
}
