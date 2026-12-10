using System.IO;
using System.Text.Json;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class TrainingConfigurationViewModelTests
{
    [TestMethod]
    public void Capture_UsesRunConfigMapperWithCurrentInputsAndClonedLayers()
    {
        var vm = new TrainingConfigurationViewModel();
        var raw = CreateCapture();
        var sourceLayers = new List<LayerRow> { CreateFullLayer() };

        var actual = vm.Capture(raw, sourceLayers);
        var expected = RunConfigMapper.Capture(raw, sourceLayers);

        Assert.AreEqual(JsonSerializer.Serialize(expected), JsonSerializer.Serialize(actual));
        Assert.AreNotSame(sourceLayers[0], actual.Layers[0]);
    }

    [TestMethod]
    public void CreateRestorePlan_UsesRunConfigMapper()
    {
        var vm = new TrainingConfigurationViewModel();
        var cfg = CreateValidConfig();

        var actual = vm.CreateRestorePlan(cfg);
        var expected = RunConfigMapper.CreateRestorePlan(cfg);

        Assert.AreEqual(JsonSerializer.Serialize(expected), JsonSerializer.Serialize(actual));
    }

    [TestMethod]
    public void SaveThenLoad_UsesRunConfigStoreAndRoundTripsFullConfig()
    {
        var tempDir = Path.Combine(Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        var path = Path.Combine(tempDir, "hyperai-run-config.json");
        try
        {
            var vm = new TrainingConfigurationViewModel();
            var cfg = CreateValidConfig();

            vm.SaveConfig(cfg, path);
            var loaded = vm.LoadConfig(path);

            Assert.AreEqual(JsonSerializer.Serialize(cfg), JsonSerializer.Serialize(loaded));
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [TestMethod]
    public void Apply_SetsSavedValuesRestoresLayersAndReappliesAfterDatasetDefaults()
    {
        var vm = new TrainingConfigurationViewModel();
        var dataset = new DatasetViewModel();
        var cfg = CreateValidConfig();
        var restore = RunConfigMapper.CreateRestorePlan(cfg);
        var calls = new List<string>();
        IReadOnlyList<LayerRow>? replaced = null;

        vm.Apply(
            cfg,
            dataset,
            layers => { replaced = layers; calls.Add($"ReplaceLayers:{layers.Count}"); },
            name =>
            {
                calls.Add($"ApplyDatasetDefaults:{name}");

                // Simulate defaults clobbering saved state; Apply must restore it.
                dataset.SpiralSamples = -1;
                dataset.SpiralClasses = -1;
                dataset.SpiralSeed = -1;
                dataset.ValidationSplit = -1;
                vm.BatchSize = -1;
                vm.Epochs = -1;
                vm.LearningRate = -1;
                vm.EarlyStop = !restore.EarlyStop;
                vm.EarlyStopPatience = -1;
                vm.EarlyStopMinDelta = -1;
                vm.Optimizer = "Adam";
                vm.Loss = "BinaryCrossEntropy";
                vm.GradientClip = -1;
                vm.AdamBeta1 = -1;
                vm.AdamBeta2 = -1;
                vm.Regularization = "L1";
                vm.RegularizationLambda = -1;
                vm.Scheduler = "ExponentialDecay";
                vm.SchedulerDecayRate = -1;
                vm.SchedulerDecaySteps = -1;
                vm.UseBatchArena = !restore.UseBatchArena;
                vm.EnableCheckpointing = !restore.EnableCheckpointing;
                vm.CheckpointDirectory = "clobbered";
                vm.CheckpointInterval = -1;
            });

        Assert.AreEqual(restore.Dataset, dataset.SelectedDataset);
        Assert.AreEqual(restore.Difficulty, dataset.Difficulty);
        Assert.AreEqual(restore.SpiralSamples, dataset.SpiralSamples);
        Assert.AreEqual(restore.SpiralClasses, dataset.SpiralClasses);
        Assert.AreEqual(restore.SpiralSeed, dataset.SpiralSeed);
        Assert.AreEqual(restore.ValidationSplit, dataset.ValidationSplit);
        Assert.AreEqual(restore.CustomPath, dataset.CustomPath);

        Assert.AreEqual(restore.BatchSize, vm.BatchSize);
        Assert.AreEqual(restore.Epochs, vm.Epochs);
        Assert.AreEqual(restore.LearningRate, vm.LearningRate);
        Assert.AreEqual(restore.EarlyStop, vm.EarlyStop);
        Assert.AreEqual(restore.EarlyStopPatience, vm.EarlyStopPatience);
        Assert.AreEqual(restore.EarlyStopMinDelta, vm.EarlyStopMinDelta);
        Assert.AreEqual(restore.Optimizer, vm.Optimizer);
        Assert.AreEqual(restore.Loss, vm.Loss);
        Assert.AreEqual(restore.GradientClip, vm.GradientClip);
        Assert.AreEqual(restore.AdamBeta1, vm.AdamBeta1);
        Assert.AreEqual(restore.AdamBeta2, vm.AdamBeta2);
        Assert.AreEqual(restore.Regularization, vm.Regularization);
        Assert.AreEqual(restore.RegularizationLambda, vm.RegularizationLambda);
        Assert.AreEqual(restore.Scheduler, vm.Scheduler);
        Assert.AreEqual(restore.SchedulerDecayRate, vm.SchedulerDecayRate);
        Assert.AreEqual(restore.SchedulerDecaySteps, vm.SchedulerDecaySteps);
        Assert.AreEqual(restore.UseBatchArena, vm.UseBatchArena);
        Assert.AreEqual(restore.EnableCheckpointing, vm.EnableCheckpointing);
        Assert.AreEqual(restore.CheckpointDirectory, vm.CheckpointDirectory);
        Assert.AreEqual(restore.CheckpointInterval, vm.CheckpointInterval);

        Assert.IsNotNull(replaced);
        Assert.AreEqual(restore.Layers.Count, replaced!.Count);
        CollectionAssert.AreEqual(
            new[] { $"ReplaceLayers:{restore.Layers.Count}", $"ApplyDatasetDefaults:{restore.Dataset}" },
            calls);
    }

    [TestMethod]
    public void Apply_NormalizesMissingOptionalSavedValues()
    {
        var vm = new TrainingConfigurationViewModel();
        var dataset = new DatasetViewModel();
        var cfg = CreateValidConfig();
        cfg.Difficulty = "";
        cfg.CustomPath = null!;
        cfg.CheckpointDirectory = "";
        cfg.Regularization = "";
        cfg.Scheduler = "";
        cfg.Dataset = null!;
        cfg.EarlyStopPatience = -1;
        cfg.EarlyStopMinDelta = -1;
        cfg.SchedulerDecaySteps = 0;
        cfg.CheckpointInterval = -1;
        cfg.Layers = null!;
        IReadOnlyList<LayerRow>? replaced = null;

        vm.Apply(cfg, dataset, layers => replaced = layers, _ => { });

        Assert.AreEqual("Spiral", dataset.SelectedDataset);
        Assert.AreEqual("Medium", dataset.Difficulty);
        Assert.AreEqual("", dataset.CustomPath);
        Assert.AreEqual("checkpoints", vm.CheckpointDirectory);
        Assert.AreEqual("None", vm.Regularization);
        Assert.AreEqual("None", vm.Scheduler);
        Assert.AreEqual(1, vm.EarlyStopPatience);
        Assert.AreEqual(0f, vm.EarlyStopMinDelta);
        Assert.AreEqual(1, vm.SchedulerDecaySteps);
        Assert.AreEqual(1, vm.CheckpointInterval);
        Assert.AreEqual(0, replaced?.Count ?? 0);
    }

    [TestMethod]
    public void Apply_PreservesCaptureOnlyClampingVsRestoreOnlyNormalization()
    {
        var vm = new TrainingConfigurationViewModel();
        var dataset = new DatasetViewModel();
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

        vm.Apply(cfg, dataset, _ => { }, _ => { });

        Assert.AreEqual(-1f, vm.LearningRate);
        Assert.AreEqual(0, vm.BatchSize);
        Assert.AreEqual(-10, vm.Epochs);
        Assert.AreEqual(0, dataset.SpiralSamples);
        Assert.AreEqual(1, dataset.SpiralClasses);
        Assert.AreEqual(2f, dataset.ValidationSplit);
        Assert.AreEqual(-1f, vm.AdamBeta1);
        Assert.AreEqual(2f, vm.AdamBeta2);
        Assert.AreEqual(-1f, vm.RegularizationLambda);
        Assert.AreEqual(-1f, vm.SchedulerDecayRate);
        Assert.AreEqual(-1f, vm.GradientClip);
    }

    private static RunConfigCapture CreateCapture() => new()
    {
        Dataset = "Spiral",
        SpiralSamples = 1234,
        SpiralClasses = 4,
        SpiralSeed = 123,
        Difficulty = "Hard",
        CustomPath = "C:\\data\\x.csv",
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
        CheckpointInterval = 5
    };

    private static UiRunConfig CreateValidConfig() => new()
    {
        Dataset = "Spiral",
        SpiralSamples = 1234,
        SpiralClasses = 4,
        SpiralSeed = 123,
        Difficulty = "Hard",
        CustomPath = "C:\\data\\x.csv",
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
        Layers = [CreateFullLayer()]
    };

    private static LayerRow CreateFullLayer() => new("Conv2D", 1, 8, "Relu", "He", dropoutRate: 0.3f, momentum: 0.8f, epsilon: 0.0001f)
    {
        KernelSize = 5,
        Stride = 2,
        Padding = 3
    };
}
