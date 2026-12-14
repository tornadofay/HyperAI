using System.IO;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class RunConfigValidatorTests
{
    [TestMethod]
    public void Validate_EmptyLayers_ReturnsRequiredLayerMessage()
    {
        var ui = ValidSpiralConfig();
        ui.Layers.Clear();

        var issues = RunConfigValidator.Validate(ui);

        Assert.AreEqual(1, issues.Count);
        Assert.AreEqual("Add at least one layer.", issues[0]);
    }

    [TestMethod]
    public void Validate_ValidSpiralNetwork_ReturnsNoIssues()
    {
        var issues = RunConfigValidator.Validate(ValidSpiralConfig());

        Assert.AreEqual(0, issues.Count, string.Join(" | ", issues));
    }

    [TestMethod]
    public void Validate_DenseChainMismatch_ReportsLayerAndSizes()
    {
        var ui = ValidSpiralConfig();
        ui.Layers[1] = new LayerRow("Dense", 32, 64, "Relu", "He");

        var issues = RunConfigValidator.Validate(ui);

        AssertContains(issues, "Layer 2: input 32 does not match previous output 64.");
    }

    [TestMethod]
    public void Validate_XorOutputMismatch_ReportsBinaryOutputRequirement()
    {
        var ui = ValidSpiralConfig();
        ui.Dataset = "XOR";
        ui.Layers =
        [
            new LayerRow("Dense", 2, 8, "Tanh", "Xavier"),
            new LayerRow("Dense", 8, 3, "Sigmoid", "Xavier")
        ];

        var issues = RunConfigValidator.Validate(ui);

        AssertContains(issues, "Last Dense layer output should be 1 for XOR.");
    }

    [TestMethod]
    public void Validate_MulticlassOutputMismatch_UsesSpiralClasses()
    {
        var ui = ValidSpiralConfig();
        ui.SpiralClasses = 4;

        var issues = RunConfigValidator.Validate(ui);

        AssertContains(issues, "Last Dense layer output should be 4 for Spiral.");
    }

    [TestMethod]
    public void Validate_Conv2DImageDataset_AcceptsConv2DFlattenDenseChain()
    {
        var ui = ValidSpiralConfig();
        ui.Dataset = "Tiny Stripes (8x8, Conv2D)";
        ui.Layers =
        [
            new LayerRow("Conv2D", 1, 8, "Relu", "He") { KernelSize = 3, Stride = 1, Padding = 1 },
            new LayerRow("Conv2D", 8, 16, "Relu", "He") { KernelSize = 3, Stride = 1, Padding = 1 },
            new LayerRow("Flatten", 0, 0, "None", "He"),
            new LayerRow("Dense", 16 * 8 * 8, 32, "Relu", "He"),
            new LayerRow("Dense", 32, 2, "Identity", "He")
        ];

        var issues = RunConfigValidator.Validate(ui);

        Assert.AreEqual(0, issues.Count, string.Join(" | ", issues));
    }

    [TestMethod]
    public void Validate_Conv2DImageDataset_RequiresConv2DFirstAndPositiveConvFields()
    {
        var ui = ValidSpiralConfig();
        ui.Dataset = "Tiny Squares (8x8, Conv2D)";

        var issues = RunConfigValidator.Validate(ui);

        AssertContains(issues, "Image datasets should start with a Conv2D layer (NCHW input).");
    }

    [TestMethod]
    public void Validate_Conv2DRequiresPositiveChannelsAndKernelSize()
    {
        var ui = ValidSpiralConfig();
        ui.Layers =
        [
            new LayerRow("Conv2D", 0, -1, "Relu", "He") { KernelSize = 0 }
        ];

        var issues = RunConfigValidator.Validate(ui);

        AssertContains(issues, "Layer 1 (Conv2D): in channels must be > 0.");
        AssertContains(issues, "Layer 1 (Conv2D): out channels must be > 0.");
        AssertContains(issues, "Layer 1 (Conv2D): kernel size must be > 0.");
    }

    [TestMethod]
    public void Validate_PlannedLayers_AreRejectedWithoutDuplicates()
    {
        var ui = ValidSpiralConfig();
        ui.Layers.Insert(0, new LayerRow("RNN (planned)", 2, 2, "Relu", "He"));
        ui.Layers.Insert(1, new LayerRow("RNN (planned)", 2, 2, "Relu", "He"));

        var issues = RunConfigValidator.Validate(ui);

        AssertContains(issues, "Planned layer(s) not implemented yet: RNN (planned). Remove them or replace with Dense/BatchNorm/Dropout.");
        Assert.AreEqual(1, issues.Count(i => i.Contains("RNN (planned)", StringComparison.Ordinal)));
    }

    [TestMethod]
    public void Validate_InvalidCoreTrainingSettings_AreReported()
    {
        var ui = ValidSpiralConfig();
        ui.BatchSize = 0;
        ui.Epochs = -1;
        ui.LearningRate = 0;
        ui.GradientClip = -1;
        ui.EarlyStop = true;
        ui.EarlyStopPatience = 0;
        ui.EarlyStopMinDelta = -0.1f;

        var issues = RunConfigValidator.Validate(ui);

        AssertContains(issues, "Batch size must be > 0.");
        AssertContains(issues, "Epochs must be > 0.");
        AssertContains(issues, "Learning rate must be > 0.");
        AssertContains(issues, "Gradient clip must be >= 0 (0 disables clipping).");
        AssertContains(issues, "Early stop patience must be > 0.");
        AssertContains(issues, "Early stop min delta must be >= 0.");
    }

    [TestMethod]
    public void Validate_AdamBetas_AreCheckedOnlyForAdam()
    {
        var adam = ValidSpiralConfig();
        adam.Optimizer = "Adam";
        adam.AdamBeta1 = 0;
        adam.AdamBeta2 = 1;

        var adamIssues = RunConfigValidator.Validate(adam);

        AssertContains(adamIssues, "Adam beta1 should be between 0 and 1.");
        AssertContains(adamIssues, "Adam beta2 should be between 0 and 1.");

        var sgd = ValidSpiralConfig();
        sgd.Optimizer = "SGD";
        sgd.AdamBeta1 = 0;
        sgd.AdamBeta2 = 1;

        var sgdIssues = RunConfigValidator.Validate(sgd);

        Assert.IsFalse(sgdIssues.Any(i => i.Contains("Adam beta", StringComparison.Ordinal)));
    }

    [TestMethod]
    public void Validate_RegularizationSchedulerCustomCsvAndCheckpointing_AreValidated()
    {
        var ui = ValidSpiralConfig();
        ui.Dataset = "Custom (CSV)";
        ui.ValidationSplit = 0.95f;
        ui.Regularization = "L2";
        ui.RegularizationLambda = -1;
        ui.Scheduler = "ExponentialDecay";
        ui.SchedulerDecayRate = 0;
        ui.SchedulerDecaySteps = 0;
        ui.EnableCheckpointing = true;
        ui.CheckpointDirectory = " ";
        ui.CheckpointInterval = 0;

        var issues = RunConfigValidator.Validate(ui);

        AssertContains(issues, "Regularization lambda must be >= 0.");
        AssertContains(issues, "Scheduler decay rate must be > 0.");
        AssertContains(issues, "Scheduler decay steps must be > 0.");
        AssertContains(issues, "Custom CSV validation split must be between 0 and 0.9.");
        AssertContains(issues, "Checkpoint folder is required when checkpointing is enabled.");
        AssertContains(issues, "Checkpoint interval must be > 0.");
    }

    [TestMethod]
    public void Validate_CustomDrawn_RequiresSavedPointsAndValidSplit()
    {
        var temp = Path.Combine(Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
        var previousLocalAppData = Environment.GetEnvironmentVariable("LOCALAPPDATA");
        Directory.CreateDirectory(temp);
        Environment.SetEnvironmentVariable("LOCALAPPDATA", temp);
        try
        {
            var ui = ValidDrawnConfig();
            DrawnDatasetStore.Clear();

            var emptyIssues = RunConfigValidator.Validate(ui);
            AssertContains(emptyIssues, "The drawn dataset is empty. Open Draw Custom Dataset..., draw points of both classes, and save.");

            DrawnDatasetStore.Save([new DrawnPoint(-0.5, 0.5, 0), new DrawnPoint(0.5, -0.5, 1)]);
            Assert.AreEqual(0, RunConfigValidator.Validate(ui).Count);

            ui.ValidationSplit = 0.95f;
            AssertContains(RunConfigValidator.Validate(ui), "Custom drawn dataset validation split must be between 0 and 0.9.");

            ui.ValidationSplit = 0.2f;
            DrawnDatasetStore.Save(
            [
                new DrawnPoint(-0.5, 0.5, 0),
                new DrawnPoint(0.5, -0.5, 1),
                new DrawnPoint(0.0, 0.5, 2)
            ]);

            var threeClassIssues = RunConfigValidator.Validate(ui);
            AssertContains(threeClassIssues, "Last Dense layer output should be 3 for Custom (Drawn).");
            AssertContains(threeClassIssues, "Drawn datasets with 3 classes use CategoricalCrossEntropy with 3 outputs.");

            ui.Loss = "CategoricalCrossEntropy";
            ui.Layers[^1] = new LayerRow("Dense", 32, 3, "Identity", "Xavier");
            Assert.AreEqual(0, RunConfigValidator.Validate(ui).Count);
        }
        finally
        {
            DrawnDatasetStore.Clear();
            Environment.SetEnvironmentVariable("LOCALAPPDATA", previousLocalAppData);
            try { Directory.Delete(temp, recursive: true); } catch { }
        }
    }

    [TestMethod]
    public void Validate_InvalidDenseSizes_AreReportedPerLayer()
    {
        var ui = ValidSpiralConfig();
        ui.Layers =
        [
            new LayerRow("Dense", 0, -1, "Relu", "He"),
            new LayerRow("Dense", 2, 2, "Relu", "He")
        ];

        var issues = RunConfigValidator.Validate(ui);

        AssertContains(issues, "Layer 1 (Dense): input size must be > 0.");
        AssertContains(issues, "Layer 1 (Dense): output size must be > 0.");
    }

    private static UiRunConfig ValidDrawnConfig() => new()
    {
        Dataset = DrawnDatasetStore.DatasetName,
        ValidationSplit = 0.2f,
        BatchSize = 32,
        Epochs = 100,
        LearningRate = 0.01f,
        Optimizer = "Adam",
        Loss = "BinaryCrossEntropy",
        Layers =
        [
            new LayerRow("Dense", 2, 32, "Tanh", "Xavier"),
            new LayerRow("Dense", 32, 1, "Sigmoid", "Xavier")
        ]
    };

    private static UiRunConfig ValidSpiralConfig() => new()
    {
        Dataset = "Spiral",
        SpiralClasses = 3,
        BatchSize = 128,
        Epochs = 100,
        LearningRate = 0.01f,
        Optimizer = "Adam",
        AdamBeta1 = 0.9f,
        AdamBeta2 = 0.999f,
        Regularization = "None",
        Scheduler = "None",
        CheckpointDirectory = "checkpoints",
        Layers =
        [
            new LayerRow("Dense", 2, 64, "Relu", "He"),
            new LayerRow("Dense", 64, 64, "Relu", "He"),
            new LayerRow("Dense", 64, 64, "Relu", "He"),
            new LayerRow("Dense", 64, 3, "Identity", "He")
        ]
    };

    private static void AssertContains(IReadOnlyList<string> issues, string expected)
    {
        Assert.IsTrue(issues.Contains(expected), $"Expected issue '{expected}'. Actual: {string.Join(" | ", issues)}");
    }
}
