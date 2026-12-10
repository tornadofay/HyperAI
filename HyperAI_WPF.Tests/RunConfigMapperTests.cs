using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class RunConfigMapperTests
{
    [TestMethod]
    public void Capture_AppliesCurrentDefaultsAndClamping()
    {
        var input = new RunConfigCapture
        {
            Dataset = null,
            Difficulty = null,
            Loss = null,
            Optimizer = null,
            Regularization = null,
            Scheduler = null,
            CustomPath = "   ",
            CheckpointDirectory = "   ",
            LearningRate = -1,
            Epochs = -5,
            BatchSize = 0,
            EarlyStopPatience = -1,
            EarlyStopMinDelta = -1,
            GradientClip = -1,
            AdamBeta1 = 0,
            AdamBeta2 = -1,
            RegularizationLambda = 0,
            SchedulerDecayRate = -1,
            SchedulerDecaySteps = -1,
            CheckpointInterval = 0,
            SpiralSamples = 0,
            SpiralClasses = 1,
            ValidationSplit = 0
        };

        var output = RunConfigMapper.Capture(input, []);

        Assert.AreEqual("Spiral", output.Dataset);
        Assert.AreEqual("Medium", output.Difficulty);
        Assert.AreEqual("CategoricalCrossEntropy", output.Loss);
        Assert.AreEqual("Adam", output.Optimizer);
        Assert.AreEqual("None", output.Regularization);
        Assert.AreEqual("None", output.Scheduler);
        Assert.AreEqual("", output.CustomPath);
        Assert.AreEqual("", output.CheckpointDirectory); // Trim turns whitespace into empty; no whitespace fallback on capture.
        Assert.AreEqual(0.01f, output.LearningRate);
        Assert.AreEqual(1, output.Epochs);
        Assert.AreEqual(1, output.BatchSize);
        Assert.AreEqual(5, output.EarlyStopPatience);
        Assert.AreEqual(0f, output.EarlyStopMinDelta);
        Assert.AreEqual(0f, output.GradientClip);
        Assert.AreEqual(0.9f, output.AdamBeta1);
        Assert.AreEqual(0.999f, output.AdamBeta2);
        Assert.AreEqual(0.0001f, output.RegularizationLambda);
        Assert.AreEqual(0.95f, output.SchedulerDecayRate);
        Assert.AreEqual(10, output.SchedulerDecaySteps);
        Assert.AreEqual(10, output.CheckpointInterval);
        Assert.AreEqual(10, output.SpiralSamples);
        Assert.AreEqual(2, output.SpiralClasses);
        Assert.AreEqual(0.2f, output.ValidationSplit);
    }

    [TestMethod]
    public void Capture_NullCheckpointDirectory_UsesCheckpointsFallback()
    {
        var output = RunConfigMapper.Capture(new RunConfigCapture { CheckpointDirectory = null }, []);

        Assert.AreEqual("checkpoints", output.CheckpointDirectory);
    }

    [TestMethod]
    public void Capture_TrimsPathsAndValidatesUpperValidationSplitBoundary()
    {
        var output = RunConfigMapper.Capture(
            new RunConfigCapture
            {
                CustomPath = "  C:\\data\\x.csv  ",
                CheckpointDirectory = "  checkpoints  ",
                ValidationSplit = 0.9f
            },
            []);

        Assert.AreEqual("C:\\data\\x.csv", output.CustomPath);
        Assert.AreEqual("checkpoints", output.CheckpointDirectory);
        Assert.AreEqual(0.2f, output.ValidationSplit);
    }

    [TestMethod]
    public void Capture_ValidationSplitBelowUpperBoundary_IsPreserved()
    {
        var output = RunConfigMapper.Capture(new RunConfigCapture { ValidationSplit = 0.899f }, []);

        Assert.AreEqual(0.899f, output.ValidationSplit);
    }

    [TestMethod]
    public void Capture_DoesNotClampAdamBetasAboveOne_LeavesValidationToRunConfigValidator()
    {
        var output = RunConfigMapper.Capture(new RunConfigCapture { AdamBeta1 = 1.2f, AdamBeta2 = 1.3f }, []);

        Assert.AreEqual(1.2f, output.AdamBeta1);
        Assert.AreEqual(1.3f, output.AdamBeta2);

        output.Layers.Add(new LayerRow("Dense", 2, 2, "Relu", "He"));
        Assert.IsTrue(RunConfigValidator.Validate(output).Any(i => i.Contains("Adam beta1")));
        Assert.IsTrue(RunConfigValidator.Validate(output).Any(i => i.Contains("Adam beta2")));
    }

    [TestMethod]
    public void Capture_ClonesLayersWithoutSharingReferencesOrLosingSettings()
    {
        var source = CreateFullLayer();
        var output = RunConfigMapper.Capture(new RunConfigCapture(), [source]);

        var copy = output.Layers.Single();
        Assert.AreNotSame(source, copy);
        AssertLayerEquals(source, copy);

        source.Type = "Flatten";
        source.InputSize = 999;
        source.KernelSize = 99;
        Assert.AreEqual("Conv2D", copy.Type);
        Assert.AreEqual(1, copy.InputSize);
        Assert.AreEqual(5, copy.KernelSize);
    }

    [TestMethod]
    public void CreateRestorePlan_AppliesOriginalRestoreNormalization()
    {
        var cfg = CreateValidConfig();
        cfg.Difficulty = " ";
        cfg.CustomPath = null!;
        cfg.CheckpointDirectory = " ";
        cfg.Regularization = "";
        cfg.Scheduler = "";
        cfg.Dataset = null!;
        cfg.EarlyStopPatience = -1;
        cfg.EarlyStopMinDelta = -1;
        cfg.SchedulerDecaySteps = 0;
        cfg.CheckpointInterval = -1;

        var restore = RunConfigMapper.CreateRestorePlan(cfg);

        Assert.AreEqual("Spiral", restore.Dataset);
        Assert.AreEqual("Medium", restore.Difficulty);
        Assert.AreEqual("", restore.CustomPath);
        Assert.AreEqual("checkpoints", restore.CheckpointDirectory);
        Assert.AreEqual("None", restore.Regularization);
        Assert.AreEqual("None", restore.Scheduler);
        Assert.AreEqual(1, restore.EarlyStopPatience);
        Assert.AreEqual(0f, restore.EarlyStopMinDelta);
        Assert.AreEqual(1, restore.SchedulerDecaySteps);
        Assert.AreEqual(1, restore.CheckpointInterval);
    }

    [TestMethod]
    public void CreateRestorePlan_DoesNotApplyCaptureOnlyClampingToOtherSavedValues()
    {
        var cfg = CreateValidConfig();
        cfg.LearningRate = -1;
        cfg.BatchSize = 0;
        cfg.Epochs = -10;
        cfg.SpiralSamples = 0;
        cfg.SpiralClasses = 1;
        cfg.ValidationSplit = 2;
        cfg.AdamBeta1 = -1;
        cfg.AdamBeta2 = 2;
        cfg.RegularizationLambda = -1;
        cfg.SchedulerDecayRate = -1;
        cfg.GradientClip = -1;

        var restore = RunConfigMapper.CreateRestorePlan(cfg);

        Assert.AreEqual(-1, restore.LearningRate);
        Assert.AreEqual(0, restore.BatchSize);
        Assert.AreEqual(-10, restore.Epochs);
        Assert.AreEqual(0, restore.SpiralSamples);
        Assert.AreEqual(1, restore.SpiralClasses);
        Assert.AreEqual(2, restore.ValidationSplit);
        Assert.AreEqual(-1, restore.AdamBeta1);
        Assert.AreEqual(2, restore.AdamBeta2);
        Assert.AreEqual(-1, restore.RegularizationLambda);
        Assert.AreEqual(-1, restore.SchedulerDecayRate);
        Assert.AreEqual(-1, restore.GradientClip);
    }

    [TestMethod]
    public void CreateRestorePlan_ClonesLayersWithoutSharingReferencesOrLosingSettings()
    {
        var source = CreateFullLayer();
        var cfg = CreateValidConfig();
        cfg.Layers = [source];

        var restore = RunConfigMapper.CreateRestorePlan(cfg);

        var copy = restore.Layers.Single();
        Assert.AreNotSame(source, copy);
        AssertLayerEquals(source, copy);
    }

    [TestMethod]
    public void CreateRestorePlan_NullLayers_ReturnsEmptyList()
    {
        var cfg = CreateValidConfig();
        cfg.Layers = null!;

        var restore = RunConfigMapper.CreateRestorePlan(cfg);

        Assert.AreEqual(0, restore.Layers.Count);
    }

    [TestMethod]
    public void CaptureRestoreRoundTrip_PreservesEveryScalarAndLayerValue()
    {
        var cfg = CreateValidConfig();
        var raw = new RunConfigCapture
        {
            Dataset = cfg.Dataset,
            SpiralSamples = cfg.SpiralSamples,
            SpiralClasses = cfg.SpiralClasses,
            SpiralSeed = cfg.SpiralSeed,
            Difficulty = cfg.Difficulty,
            CustomPath = cfg.CustomPath,
            ValidationSplit = cfg.ValidationSplit,
            BatchSize = cfg.BatchSize,
            Epochs = cfg.Epochs,
            LearningRate = cfg.LearningRate,
            EarlyStop = cfg.EarlyStop,
            EarlyStopPatience = cfg.EarlyStopPatience,
            EarlyStopMinDelta = cfg.EarlyStopMinDelta,
            Optimizer = cfg.Optimizer,
            Loss = cfg.Loss,
            AdamBeta1 = cfg.AdamBeta1,
            AdamBeta2 = cfg.AdamBeta2,
            GradientClip = cfg.GradientClip,
            UseBatchArena = cfg.UseBatchArena,
            Regularization = cfg.Regularization,
            RegularizationLambda = cfg.RegularizationLambda,
            Scheduler = cfg.Scheduler,
            SchedulerDecayRate = cfg.SchedulerDecayRate,
            SchedulerDecaySteps = cfg.SchedulerDecaySteps,
            EnableCheckpointing = cfg.EnableCheckpointing,
            CheckpointDirectory = cfg.CheckpointDirectory,
            CheckpointInterval = cfg.CheckpointInterval
        };

        var captured = RunConfigMapper.Capture(raw, cfg.Layers);
        var restored = RunConfigMapper.CreateRestorePlan(captured);

        Assert.AreEqual(cfg.Dataset, restored.Dataset);
        Assert.AreEqual(cfg.SpiralSamples, restored.SpiralSamples);
        Assert.AreEqual(cfg.SpiralClasses, restored.SpiralClasses);
        Assert.AreEqual(cfg.SpiralSeed, restored.SpiralSeed);
        Assert.AreEqual(cfg.Difficulty, restored.Difficulty);
        Assert.AreEqual(cfg.CustomPath, restored.CustomPath);
        Assert.AreEqual(cfg.ValidationSplit, restored.ValidationSplit);
        Assert.AreEqual(cfg.BatchSize, restored.BatchSize);
        Assert.AreEqual(cfg.Epochs, restored.Epochs);
        Assert.AreEqual(cfg.LearningRate, restored.LearningRate);
        Assert.AreEqual(cfg.EarlyStop, restored.EarlyStop);
        Assert.AreEqual(cfg.EarlyStopPatience, restored.EarlyStopPatience);
        Assert.AreEqual(cfg.EarlyStopMinDelta, restored.EarlyStopMinDelta);
        Assert.AreEqual(cfg.Optimizer, restored.Optimizer);
        Assert.AreEqual(cfg.Loss, restored.Loss);
        Assert.AreEqual(cfg.AdamBeta1, restored.AdamBeta1);
        Assert.AreEqual(cfg.AdamBeta2, restored.AdamBeta2);
        Assert.AreEqual(cfg.GradientClip, restored.GradientClip);
        Assert.AreEqual(cfg.UseBatchArena, restored.UseBatchArena);
        Assert.AreEqual(cfg.Regularization, restored.Regularization);
        Assert.AreEqual(cfg.RegularizationLambda, restored.RegularizationLambda);
        Assert.AreEqual(cfg.Scheduler, restored.Scheduler);
        Assert.AreEqual(cfg.SchedulerDecayRate, restored.SchedulerDecayRate);
        Assert.AreEqual(cfg.SchedulerDecaySteps, restored.SchedulerDecaySteps);
        Assert.AreEqual(cfg.EnableCheckpointing, restored.EnableCheckpointing);
        Assert.AreEqual(cfg.CheckpointDirectory, restored.CheckpointDirectory);
        Assert.AreEqual(cfg.CheckpointInterval, restored.CheckpointInterval);
        AssertLayerEquals(cfg.Layers[0], restored.Layers[0]);
    }

    private static UiRunConfig CreateValidConfig() => new()
    {
        Dataset = "Spiral",
        SpiralSamples = 1234,
        SpiralClasses = 4,
        SpiralSeed = 123,
        Difficulty = "Hard",
        CustomPath = "C:\\data\\training.csv",
        ValidationSplit = 0.3f,
        BatchSize = 64,
        Epochs = 250,
        LearningRate = 0.005f,
        EarlyStop = false,
        EarlyStopPatience = 12,
        EarlyStopMinDelta = 0.001f,
        Optimizer = "SGD",
        Loss = "MeanSquaredError",
        AdamBeta1 = 0.8f,
        AdamBeta2 = 0.95f,
        GradientClip = 0.5f,
        UseBatchArena = false,
        Regularization = "L2",
        RegularizationLambda = 0.01f,
        Scheduler = "ExponentialDecay",
        SchedulerDecayRate = 0.9f,
        SchedulerDecaySteps = 15,
        EnableCheckpointing = true,
        CheckpointDirectory = "C:\\checkpoints",
        CheckpointInterval = 5,
        Layers = [new LayerRow("Dense", 2, 4, "Relu", "He")]
    };

    private static LayerRow CreateFullLayer() => new("Conv2D", 1, 8, "Relu", "He", dropoutRate: 0.3f, momentum: 0.8f, epsilon: 0.0001f)
    {
        KernelSize = 5,
        Stride = 2,
        Padding = 3
    };

    private static void AssertLayerEquals(LayerRow expected, LayerRow actual)
    {
        Assert.AreEqual(expected.Type, actual.Type);
        Assert.AreEqual(expected.InputSize, actual.InputSize);
        Assert.AreEqual(expected.OutputSize, actual.OutputSize);
        Assert.AreEqual(expected.Activation, actual.Activation);
        Assert.AreEqual(expected.Initializer, actual.Initializer);
        Assert.AreEqual(expected.DropoutRate, actual.DropoutRate);
        Assert.AreEqual(expected.Momentum, actual.Momentum);
        Assert.AreEqual(expected.Epsilon, actual.Epsilon);
        Assert.AreEqual(expected.KernelSize, actual.KernelSize);
        Assert.AreEqual(expected.Stride, actual.Stride);
        Assert.AreEqual(expected.Padding, actual.Padding);
    }
}
