using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class PresetFactoryTests
{
    private static readonly string[] AllDatasets =
    [
        "XOR",
        "Noisy XOR",
        "Spiral",
        "Circles",
        "Moons",
        "Gaussian Blobs",
        "Concentric Rings",
        "Checkerboard",
        "Pinwheel",
        "Tiny Stripes (8x8, Conv2D)",
        "Tiny Squares (8x8, Conv2D)",
        "Custom (CSV)",
        "Custom (Drawn)"
    ];

    [TestMethod]
    public void GetPresetHint_PreservesOriginalTextAndFallback()
    {
        var expected = new Dictionary<string, string>
        {
            [PresetFactory.RecommendedPreset] = "Uses the recommended network and training defaults for the selected dataset.",
            ["MLP Small (fast)"] = "Small 2-layer MLP. Fast, good for quick experiments.",
            ["MLP Medium"] = "Balanced 3-layer MLP for most 2D datasets.",
            ["MLP Deep"] = "Deeper MLP for harder boundaries (spiral/pinwheel/checkerboard).",
            ["MLP Wide"] = "Wider MLP (more neurons) with fewer layers.",
            ["Tanh Deep"] = "Tanh-based MLP, often good for XOR/noisy XOR and smooth boundaries.",
            ["BatchNorm + MLP"] = "MLP with BatchNorm for more stable/deeper training.",
            [PresetFactory.Conv2DImagePreset] = "Conv2D + Flatten + Dense for image datasets (Tiny Stripes/Squares)."
        };

        foreach (var (preset, hint) in expected)
            Assert.AreEqual(hint, PresetFactory.GetPresetHint(preset), preset);

        Assert.AreEqual("Preset auto-adjusts to dataset input/output/classes.", PresetFactory.GetPresetHint("unknown"));
        Assert.AreEqual("Preset auto-adjusts to dataset input/output/classes.", PresetFactory.GetPresetHint(null));
    }

    [TestMethod]
    public void NamedPresetBlocking_UsesImageDatasetRulesAndOriginalMessages()
    {
        const string conv2DBlocked = "Conv2D (image) preset is for image datasets (Tiny Stripes / Tiny Squares). Select an image dataset first.";
        const string imageBlocked = "This is an image dataset. Use the 'Conv2D (image)' or 'Recommended (Auto)' preset.";

        Assert.IsNull(PresetFactory.GetNamedPresetBlockingMessage("Spiral", "MLP Medium"));
        Assert.IsNull(PresetFactory.GetNamedPresetBlockingMessage("Tiny Stripes (8x8, Conv2D)", PresetFactory.Conv2DImagePreset));
        Assert.IsNull(PresetFactory.GetNamedPresetBlockingMessage("Tiny Squares (8x8, Conv2D)", PresetFactory.Conv2DImagePreset));
        Assert.AreEqual(conv2DBlocked, PresetFactory.GetNamedPresetBlockingMessage("Spiral", PresetFactory.Conv2DImagePreset));
        Assert.AreEqual(imageBlocked, PresetFactory.GetNamedPresetBlockingMessage("Tiny Stripes (8x8, Conv2D)", "MLP Medium"));
    }

    [TestMethod]
    public void CreateDatasetPreset_Xor_ReturnsOriginalLayersAndSettings()
    {
        var p = PresetFactory.CreateDatasetPreset("XOR", spiralClasses: 3);

        Assert.AreEqual("XOR", p.DatasetSelection);
        Assert.AreEqual(4, p.BatchSize);
        Assert.AreEqual(300, p.Epochs);
        Assert.AreEqual(0.05f, p.LearningRate);
        Assert.AreEqual("BinaryCrossEntropy", p.Loss);
        Assert.AreEqual("Adam", p.Optimizer);
        Assert.IsFalse(p.EarlyStop);
        Assert.IsNull(p.EarlyStopPatience);
        Assert.IsNull(p.EarlyStopMinDelta);
        AssertLayer(p.Layers[0], "Dense", 2, 8, "Tanh", "Xavier");
        AssertLayer(p.Layers[1], "Dense", 8, 1, "Sigmoid", "Xavier");
    }

    [TestMethod]
    public void CreateDatasetPreset_Spiral_UsesRequestedClassesWithMinimumTwo()
    {
        var two = PresetFactory.CreateDatasetPreset("Spiral", spiralClasses: 1);
        var four = PresetFactory.CreateDatasetPreset("Spiral", spiralClasses: 4);

        Assert.AreEqual(2, two.Layers[^1].OutputSize);
        Assert.AreEqual(4, four.Layers[^1].OutputSize);
        Assert.AreEqual(256, four.BatchSize);
        Assert.AreEqual(300, four.Epochs);
        Assert.AreEqual(0.01f, four.LearningRate);
        Assert.AreEqual(20, four.EarlyStopPatience);
        Assert.AreEqual(0.0001f, four.EarlyStopMinDelta);
        AssertLayer(four.Layers[0], "Dense", 2, 64, "Relu", "He");
        AssertLayer(four.Layers[1], "Dense", 64, 64, "Relu", "He");
        AssertLayer(four.Layers[2], "Dense", 64, 64, "Relu", "He");
        AssertLayer(four.Layers[3], "Dense", 64, 4, "Identity", "He");
    }

    [TestMethod]
    [DataRow("Circles")]
    [DataRow("Moons")]
    public void CreateDatasetPreset_CirclesAndMoons_ReturnOriginalTwoClassNetwork(string dataset)
    {
        var p = PresetFactory.CreateDatasetPreset(dataset, spiralClasses: 5);

        Assert.AreEqual(dataset, p.DatasetSelection);
        Assert.AreEqual(64, p.BatchSize);
        Assert.AreEqual(300, p.Epochs);
        Assert.AreEqual("CategoricalCrossEntropy", p.Loss);
        Assert.AreEqual(20, p.EarlyStopPatience);
        AssertLayer(p.Layers[0], "Dense", 2, 32, "Relu", "He");
        AssertLayer(p.Layers[1], "Dense", 32, 32, "Relu", "He");
        AssertLayer(p.Layers[2], "Dense", 32, 16, "Relu", "He");
        AssertLayer(p.Layers[3], "Dense", 16, 2, "Identity", "He");
    }

    [TestMethod]
    public void CreateDatasetPreset_GaussianBlobs_UsesClassesWithMinimumTwo()
    {
        var p = PresetFactory.CreateDatasetPreset("Gaussian Blobs", spiralClasses: 1);

        Assert.AreEqual(64, p.BatchSize);
        Assert.AreEqual(200, p.Epochs);
        Assert.AreEqual(15, p.EarlyStopPatience);
        AssertLayer(p.Layers[0], "Dense", 2, 16, "Relu", "He");
        AssertLayer(p.Layers[1], "Dense", 16, 16, "Relu", "He");
        AssertLayer(p.Layers[2], "Dense", 16, 2, "Identity", "He");
    }

    [TestMethod]
    public void CreateDatasetPreset_NoisyXor_ReturnsOriginalLayersAndSettings()
    {
        var p = PresetFactory.CreateDatasetPreset("Noisy XOR", spiralClasses: 3);

        Assert.AreEqual(32, p.BatchSize);
        Assert.AreEqual(400, p.Epochs);
        Assert.AreEqual("BinaryCrossEntropy", p.Loss);
        Assert.AreEqual(30, p.EarlyStopPatience);
        AssertLayer(p.Layers[0], "Dense", 2, 16, "Tanh", "Xavier");
        AssertLayer(p.Layers[1], "Dense", 16, 16, "Tanh", "Xavier");
        AssertLayer(p.Layers[2], "Dense", 16, 1, "Sigmoid", "Xavier");
    }

    [TestMethod]
    public void CreateDatasetPreset_ConcentricRings_UsesClassesWithMinimumTwo()
    {
        var p = PresetFactory.CreateDatasetPreset("Concentric Rings", spiralClasses: 1);

        Assert.AreEqual(128, p.BatchSize);
        Assert.AreEqual(300, p.Epochs);
        Assert.AreEqual(20, p.EarlyStopPatience);
        AssertLayer(p.Layers[0], "Dense", 2, 32, "Relu", "He");
        AssertLayer(p.Layers[1], "Dense", 32, 32, "Relu", "He");
        AssertLayer(p.Layers[2], "Dense", 32, 2, "Identity", "He");
    }

    [TestMethod]
    public void CreateDatasetPreset_Checkerboard_ReturnsOriginalMixedActivations()
    {
        var p = PresetFactory.CreateDatasetPreset("Checkerboard", spiralClasses: 5);

        Assert.AreEqual(128, p.BatchSize);
        Assert.AreEqual(400, p.Epochs);
        Assert.AreEqual(0.005f, p.LearningRate);
        Assert.AreEqual(30, p.EarlyStopPatience);
        AssertLayer(p.Layers[0], "Dense", 2, 64, "Tanh", "Xavier");
        AssertLayer(p.Layers[1], "Dense", 64, 64, "Tanh", "Xavier");
        AssertLayer(p.Layers[2], "Dense", 64, 32, "Relu", "He");
        AssertLayer(p.Layers[3], "Dense", 32, 2, "Identity", "He");
    }

    [TestMethod]
    public void CreateDatasetPreset_Pinwheel_UsesClassesWithMinimumThree()
    {
        var p = PresetFactory.CreateDatasetPreset("Pinwheel", spiralClasses: 1);

        Assert.AreEqual(128, p.BatchSize);
        Assert.AreEqual(400, p.Epochs);
        Assert.AreEqual(25, p.EarlyStopPatience);
        AssertLayer(p.Layers[0], "Dense", 2, 64, "Relu", "He");
        AssertLayer(p.Layers[1], "Dense", 64, 64, "Relu", "He");
        AssertLayer(p.Layers[2], "Dense", 64, 64, "Relu", "He");
        AssertLayer(p.Layers[3], "Dense", 64, 3, "Identity", "He");
    }

    [TestMethod]
    [DataRow("Tiny Stripes (8x8, Conv2D)")]
    [DataRow("Tiny Squares (8x8, Conv2D)")]
    public void CreateDatasetPreset_ImageDatasets_ReturnConv2DImageNetwork(string dataset)
    {
        var p = PresetFactory.CreateDatasetPreset(dataset, spiralClasses: 5);

        Assert.IsNull(p.DatasetSelection); // caller has already selected the image dataset
        Assert.AreEqual(32, p.BatchSize);
        Assert.AreEqual(25, p.Epochs);
        Assert.AreEqual(5, p.EarlyStopPatience);
        Assert.AreEqual(0.001f, p.EarlyStopMinDelta);
        Assert.AreEqual(5, p.Layers.Count);
        AssertLayer(p.Layers[0], "Conv2D", 1, 8, "Relu", "He");
        Assert.AreEqual(3, p.Layers[0].KernelSize);
        Assert.AreEqual(1, p.Layers[0].Stride);
        Assert.AreEqual(1, p.Layers[0].Padding);
        AssertLayer(p.Layers[1], "Conv2D", 8, 16, "Relu", "He");
        Assert.AreEqual(3, p.Layers[1].KernelSize);
        Assert.AreEqual(1, p.Layers[1].Stride);
        Assert.AreEqual(1, p.Layers[1].Padding);
        AssertLayer(p.Layers[2], "Flatten", 0, 0, "None", "He");
        AssertLayer(p.Layers[3], "Dense", 16 * 8 * 8, 32, "Relu", "He");
        AssertLayer(p.Layers[4], "Dense", 32, 2, "Identity", "He");
    }

    [TestMethod]
    public void CreateDatasetPreset_UnknownDataset_ReturnsCustomCsvDefaults()
    {
        var p = PresetFactory.CreateDatasetPreset("unknown", spiralClasses: 3);

        Assert.AreEqual("Custom (CSV)", p.DatasetSelection);
        Assert.AreEqual(64, p.BatchSize);
        Assert.AreEqual(200, p.Epochs);
        Assert.AreEqual(15, p.EarlyStopPatience);
        AssertLayer(p.Layers[0], "Dense", 2, 32, "Relu", "He");
        AssertLayer(p.Layers[1], "Dense", 32, 16, "Relu", "He");
        AssertLayer(p.Layers[2], "Dense", 16, 2, "Identity", "He");
    }

    [TestMethod]
    public void CreateDatasetPreset_EveryBuiltInDataset_ReturnsValidPreset()
    {
        foreach (var dataset in AllDatasets)
        {
            var p = PresetFactory.CreateDatasetPreset(dataset, spiralClasses: 3);

            Assert.IsTrue(p.Layers.Count > 0, dataset);
            Assert.IsTrue(p.BatchSize > 0, dataset);
            Assert.IsTrue(p.Epochs > 0, dataset);
            Assert.IsTrue(p.LearningRate > 0, dataset);
            Assert.IsFalse(string.IsNullOrWhiteSpace(p.Loss), dataset);
            Assert.IsTrue(p.EarlyStopPatience is null or > 0, dataset);
            Assert.IsTrue(p.EarlyStopMinDelta is null or >= 0, dataset);
        }
    }

    [TestMethod]
    public void CreateNamedNetworkPreset_MlpSmall_ReturnsTwoDenseLayersAndSettings()
    {
        var p = PresetFactory.CreateNamedNetworkPreset("Spiral", "MLP Small (fast)", classCount: 4);

        Assert.AreEqual(120, p.Epochs);
        Assert.AreEqual(64, p.BatchSize);
        Assert.AreEqual(0.01f, p.LearningRate);
        Assert.AreEqual("CategoricalCrossEntropy", p.Loss);
        Assert.AreEqual("Adam", p.Optimizer);
        Assert.IsTrue(p.EarlyStop);
        Assert.AreEqual(20, p.EarlyStopPatience);
        Assert.AreEqual(0.0001f, p.EarlyStopMinDelta);
        Assert.AreEqual(2, p.Layers.Count);
        AssertLayer(p.Layers[0], "Dense", 2, 16, "Relu", "He");
        AssertLayer(p.Layers[1], "Dense", 16, 4, "Identity", "He");
    }

    [TestMethod]
    public void CreateNamedNetworkPreset_MlpMedium_IsDefaultForUnknownPreset()
    {
        var p = PresetFactory.CreateNamedNetworkPreset("Spiral", "unknown", classCount: 4);

        Assert.AreEqual(250, p.Epochs);
        Assert.AreEqual(128, p.BatchSize);
        Assert.AreEqual(0.01f, p.LearningRate);
        Assert.AreEqual(3, p.Layers.Count);
        AssertLayer(p.Layers[0], "Dense", 2, 64, "Relu", "He");
        AssertLayer(p.Layers[1], "Dense", 64, 64, "Relu", "He");
        AssertLayer(p.Layers[2], "Dense", 64, 4, "Identity", "He");
    }

    [TestMethod]
    public void CreateNamedNetworkPreset_MlpDeep_ReturnsFourDenseLayersAndSettings()
    {
        var p = PresetFactory.CreateNamedNetworkPreset("Spiral", "MLP Deep", classCount: 4);

        Assert.AreEqual(350, p.Epochs);
        Assert.AreEqual(128, p.BatchSize);
        Assert.AreEqual(4, p.Layers.Count);
        AssertLayer(p.Layers[0], "Dense", 2, 64, "Relu", "He");
        AssertLayer(p.Layers[1], "Dense", 64, 64, "Relu", "He");
        AssertLayer(p.Layers[2], "Dense", 64, 64, "Relu", "He");
        AssertLayer(p.Layers[3], "Dense", 64, 4, "Identity", "He");
    }

    [TestMethod]
    public void CreateNamedNetworkPreset_MlpWide_ReturnsWideNetworkAndSettings()
    {
        var p = PresetFactory.CreateNamedNetworkPreset("Spiral", "MLP Wide", classCount: 4);

        Assert.AreEqual(250, p.Epochs);
        Assert.AreEqual(128, p.BatchSize);
        Assert.AreEqual(0.005f, p.LearningRate);
        AssertLayer(p.Layers[0], "Dense", 2, 128, "Relu", "He");
        AssertLayer(p.Layers[1], "Dense", 128, 64, "Relu", "He");
        AssertLayer(p.Layers[2], "Dense", 64, 4, "Identity", "He");
    }

    [TestMethod]
    public void CreateNamedNetworkPreset_TanhDeep_ReturnsXavierTanhNetworkAndBinaryBatchSetting()
    {
        var binary = PresetFactory.CreateNamedNetworkPreset("XOR", "Tanh Deep", classCount: 3);
        var multiclass = PresetFactory.CreateNamedNetworkPreset("Spiral", "Tanh Deep", classCount: 3);

        Assert.AreEqual(400, binary.Epochs);
        Assert.AreEqual(16, binary.BatchSize);
        Assert.AreEqual(64, multiclass.BatchSize);
        Assert.AreEqual("BinaryCrossEntropy", binary.Loss);
        Assert.AreEqual("CategoricalCrossEntropy", multiclass.Loss);
        AssertLayer(binary.Layers[0], "Dense", 2, 32, "Tanh", "Xavier");
        AssertLayer(binary.Layers[1], "Dense", 32, 32, "Tanh", "Xavier");
        AssertLayer(binary.Layers[2], "Dense", 32, 16, "Tanh", "Xavier");
        AssertLayer(binary.Layers[3], "Dense", 16, 1, "Sigmoid", "Xavier");
    }

    [TestMethod]
    public void CreateNamedNetworkPreset_BatchNorm_ReturnsBatchNormParamsAndSettings()
    {
        var p = PresetFactory.CreateNamedNetworkPreset("Spiral", "BatchNorm + MLP", classCount: 4);

        Assert.AreEqual(300, p.Epochs);
        Assert.AreEqual(128, p.BatchSize);
        Assert.AreEqual(5, p.Layers.Count);
        AssertLayer(p.Layers[0], "Dense", 2, 64, "Relu", "He");
        AssertLayer(p.Layers[1], "BatchNorm", 64, 64, "None", "He");
        Assert.AreEqual(0.2f, p.Layers[1].DropoutRate);
        Assert.AreEqual(0.9f, p.Layers[1].Momentum);
        Assert.AreEqual(0.00001f, p.Layers[1].Epsilon);
        AssertLayer(p.Layers[2], "Dense", 64, 64, "Relu", "He");
        AssertLayer(p.Layers[3], "BatchNorm", 64, 64, "None", "He");
        AssertLayer(p.Layers[4], "Dense", 64, 4, "Identity", "He");
    }

    [TestMethod]
    public void CreateNamedNetworkPreset_Checkerboard_UsesTanhForHiddenLayersWhenNotTanhDeep()
    {
        var p = PresetFactory.CreateNamedNetworkPreset("Checkerboard", "MLP Medium", classCount: 3);

        AssertLayer(p.Layers[0], "Dense", 2, 64, "Tanh", "Xavier");
        AssertLayer(p.Layers[1], "Dense", 64, 64, "Tanh", "Xavier");
        AssertLayer(p.Layers[2], "Dense", 64, 2, "Identity", "Xavier");
    }

    [TestMethod]
    public void CreateNamedNetworkPreset_BinaryDatasets_UseSingleSigmoidOutput()
    {
        var xor = PresetFactory.CreateNamedNetworkPreset("XOR", "MLP Medium", classCount: 4);
        var noisy = PresetFactory.CreateNamedNetworkPreset("Noisy XOR", "MLP Medium", classCount: 4);

        Assert.AreEqual(1, xor.Layers[^1].OutputSize);
        Assert.AreEqual("Sigmoid", xor.Layers[^1].Activation);
        Assert.AreEqual("BinaryCrossEntropy", xor.Loss);
        Assert.AreEqual(1, noisy.Layers[^1].OutputSize);
        Assert.AreEqual("Sigmoid", noisy.Layers[^1].Activation);
        Assert.AreEqual("BinaryCrossEntropy", noisy.Loss);
    }

    [TestMethod]
    public void CreateDatasetDefaults_Xor_ReturnsOriginalSettings()
    {
        var d = PresetFactory.CreateDatasetDefaults("XOR", currentClasses: 3, currentSamples: 100);

        Assert.IsFalse(d.DifficultyEnabled);
        Assert.IsFalse(d.SeedEnabled);
        Assert.IsFalse(d.ValidationSplitEnabled);
        Assert.IsFalse(d.SamplesEnabled);
        Assert.IsFalse(d.ClassesEnabled);
        Assert.AreEqual("BinaryCrossEntropy", d.Loss);
        Assert.AreEqual(4, d.BatchSize);
        Assert.AreEqual(150, d.Epochs);
        Assert.AreEqual(0.01f, d.LearningRate);
        Assert.AreEqual(2, d.SpiralClasses);
        Assert.IsNull(d.SpiralSamples);
    }

    [TestMethod]
    public void CreateDatasetDefaults_NoisyXor_SetsSamplesOnlyWhenCurrentSamplesNotPositive()
    {
        var empty = PresetFactory.CreateDatasetDefaults("Noisy XOR", currentClasses: 3, currentSamples: 0);
        var populated = PresetFactory.CreateDatasetDefaults("Noisy XOR", currentClasses: 3, currentSamples: 500);

        Assert.AreEqual(200, empty.SpiralSamples);
        Assert.IsNull(populated.SpiralSamples);
        Assert.AreEqual(2, empty.SpiralClasses);
        Assert.IsFalse(empty.ClassesEnabled);
        Assert.AreEqual("BinaryCrossEntropy", empty.Loss);
        Assert.AreEqual(32, empty.BatchSize);
        Assert.AreEqual(300, empty.Epochs);
    }

    [TestMethod]
    public void CreateDatasetDefaults_Spiral_AdjustsClassesOnlyWhenCurrentlyTwo()
    {
        var adjusted = PresetFactory.CreateDatasetDefaults("Spiral", currentClasses: 2, currentSamples: 100);
        var unchanged = PresetFactory.CreateDatasetDefaults("Spiral", currentClasses: 4, currentSamples: 100);

        Assert.AreEqual(3, adjusted.SpiralClasses);
        Assert.IsNull(unchanged.SpiralClasses);
        Assert.IsTrue(adjusted.ClassesEnabled);
        Assert.AreEqual(3000, adjusted.BatchSize);
        Assert.AreEqual(200, adjusted.Epochs);
    }

    [TestMethod]
    [DataRow("Circles", 200, 128)]
    [DataRow("Moons", 200, 128)]
    public void CreateDatasetDefaults_CirclesAndMoons_ReturnTwoClassSettings(string dataset, int epochs, int batchSize)
    {
        var d = PresetFactory.CreateDatasetDefaults(dataset, currentClasses: 4, currentSamples: 100);

        Assert.AreEqual(2, d.SpiralClasses);
        Assert.IsFalse(d.ClassesEnabled);
        Assert.AreEqual(epochs, d.Epochs);
        Assert.AreEqual(batchSize, d.BatchSize);
    }

    [TestMethod]
    public void CreateDatasetDefaults_GaussianBlobs_AdjustsClassesOnlyWhenCurrentlyTwo()
    {
        var adjusted = PresetFactory.CreateDatasetDefaults("Gaussian Blobs", currentClasses: 2, currentSamples: 100);
        var unchanged = PresetFactory.CreateDatasetDefaults("Gaussian Blobs", currentClasses: 4, currentSamples: 100);

        Assert.AreEqual(3, adjusted.SpiralClasses);
        Assert.IsNull(unchanged.SpiralClasses);
        Assert.IsTrue(adjusted.ClassesEnabled);
        Assert.AreEqual(150, adjusted.Epochs);
        Assert.AreEqual(128, adjusted.BatchSize);
    }

    [TestMethod]
    public void CreateDatasetDefaults_ConcentricRings_AdjustsClassesOnlyWhenCurrentlyTwo()
    {
        var adjusted = PresetFactory.CreateDatasetDefaults("Concentric Rings", currentClasses: 2, currentSamples: 100);
        var unchanged = PresetFactory.CreateDatasetDefaults("Concentric Rings", currentClasses: 4, currentSamples: 100);

        Assert.AreEqual(3, adjusted.SpiralClasses);
        Assert.IsNull(unchanged.SpiralClasses);
        Assert.AreEqual(250, adjusted.Epochs);
    }

    [TestMethod]
    public void CreateDatasetDefaults_Checkerboard_ReturnsTwoClassSettings()
    {
        var d = PresetFactory.CreateDatasetDefaults("Checkerboard", currentClasses: 4, currentSamples: 100);

        Assert.AreEqual(2, d.SpiralClasses);
        Assert.IsFalse(d.ClassesEnabled);
        Assert.AreEqual(300, d.Epochs);
        Assert.AreEqual(128, d.BatchSize);
    }

    [TestMethod]
    public void CreateDatasetDefaults_Pinwheel_RaisesClassesOnlyWhenCurrentlyBelowThree()
    {
        var adjusted = PresetFactory.CreateDatasetDefaults("Pinwheel", currentClasses: 2, currentSamples: 100);
        var unchanged = PresetFactory.CreateDatasetDefaults("Pinwheel", currentClasses: 4, currentSamples: 100);

        Assert.AreEqual(5, adjusted.SpiralClasses);
        Assert.IsNull(unchanged.SpiralClasses);
        Assert.IsTrue(adjusted.ClassesEnabled);
        Assert.AreEqual(300, adjusted.Epochs);
        Assert.AreEqual(128, adjusted.BatchSize);
    }

    [TestMethod]
    [DataRow("Tiny Stripes (8x8, Conv2D)")]
    [DataRow("Tiny Squares (8x8, Conv2D)")]
    public void CreateDatasetDefaults_ImageDatasets_ReturnImageSettings(string dataset)
    {
        var d = PresetFactory.CreateDatasetDefaults(dataset, currentClasses: 4, currentSamples: 0);

        Assert.AreEqual(32, d.BatchSize);
        Assert.AreEqual(30, d.Epochs);
        Assert.AreEqual(200, d.SpiralSamples);
        Assert.AreEqual(2, d.SpiralClasses);
        Assert.IsFalse(d.ClassesEnabled);
        Assert.IsTrue(d.SamplesEnabled);
        Assert.AreEqual("CategoricalCrossEntropy", d.Loss);
    }

    [TestMethod]
    public void CreateDatasetDefaults_CustomCsv_ReturnsDefaultSettingsWithValidationSplitEnabled()
    {
        var d = PresetFactory.CreateDatasetDefaults("Custom (CSV)", currentClasses: 4, currentSamples: 100);

        Assert.IsTrue(d.ValidationSplitEnabled);
        Assert.IsFalse(d.DifficultyEnabled);
        Assert.IsFalse(d.SamplesEnabled);
        Assert.IsTrue(d.ClassesEnabled);
        Assert.AreEqual(64, d.BatchSize);
        Assert.AreEqual(100, d.Epochs);
        Assert.AreEqual(0.01f, d.LearningRate);
    }

    [TestMethod]
    public void CreateDatasetDefaults_CustomDrawn_UsesBinarySettingsAndValidationSplit()
    {
        var d = PresetFactory.CreateDatasetDefaults("Custom (Drawn)", currentClasses: 2, currentSamples: 100);

        Assert.IsTrue(d.ValidationSplitEnabled);
        Assert.IsTrue(d.SeedEnabled);
        Assert.IsFalse(d.DifficultyEnabled);
        Assert.IsFalse(d.SamplesEnabled);
        Assert.IsFalse(d.ClassesEnabled);
        Assert.AreEqual(2, d.SpiralClasses);
        Assert.AreEqual("BinaryCrossEntropy", d.Loss);
        Assert.AreEqual(32, d.BatchSize);
        Assert.AreEqual(300, d.Epochs);
    }

    [TestMethod]
    public void CreateDatasetDefaults_CustomDrawnThreeClasses_UsesCategoricalLoss()
    {
        var d = PresetFactory.CreateDatasetDefaults("Custom (Drawn)", currentClasses: 3, currentSamples: 100);

        Assert.AreEqual(3, d.SpiralClasses);
        Assert.AreEqual("CategoricalCrossEntropy", d.Loss);
        Assert.IsFalse(d.ClassesEnabled);
    }

    [TestMethod]
    public void CreateDatasetPreset_CustomDrawn_MatchesClassCount()
    {
        var binary = PresetFactory.CreateDatasetPreset("Custom (Drawn)", spiralClasses: 2);
        var ternary = PresetFactory.CreateDatasetPreset("Custom (Drawn)", spiralClasses: 3);

        AssertLayer(binary.Layers[^1], "Dense", 32, 1, "Sigmoid", "Xavier");
        Assert.AreEqual("BinaryCrossEntropy", binary.Loss);

        AssertLayer(ternary.Layers[^1], "Dense", 32, 3, "Identity", "Xavier");
        Assert.AreEqual("CategoricalCrossEntropy", ternary.Loss);
    }

    [TestMethod]
    public void CreateNamedNetworkPreset_CustomDrawn_MatchesClassCount()
    {
        var binary = PresetFactory.CreateNamedNetworkPreset("Custom (Drawn)", "MLP Small (fast)", classCount: 2);
        var ternary = PresetFactory.CreateNamedNetworkPreset("Custom (Drawn)", "MLP Small (fast)", classCount: 3);

        Assert.AreEqual(1, binary.Layers[^1].OutputSize);
        Assert.AreEqual("Sigmoid", binary.Layers[^1].Activation);
        Assert.AreEqual("BinaryCrossEntropy", binary.Loss);

        Assert.AreEqual(3, ternary.Layers[^1].OutputSize);
        Assert.AreEqual("Identity", ternary.Layers[^1].Activation);
        Assert.AreEqual("CategoricalCrossEntropy", ternary.Loss);
    }

    private static void AssertLayer(LayerRow layer, string type, int inputSize, int outputSize, string activation, string initializer)
    {
        Assert.AreEqual(type, layer.Type);
        Assert.AreEqual(inputSize, layer.InputSize);
        Assert.AreEqual(outputSize, layer.OutputSize);
        Assert.AreEqual(activation, layer.Activation);
        Assert.AreEqual(initializer, layer.Initializer);
    }
}
