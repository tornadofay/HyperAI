using System.IO;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class RunConfigStoreTests
{
    [TestMethod]
    public void SaveThenLoad_RoundTripsEntireConfigIncludingLayers()
    {
        var path = CreateTempPath();
        try
        {
            var config = CreateNonDefaultConfig();

            RunConfigStore.Save(config, path);
            var loaded = RunConfigStore.Load(path);

            Assert.AreEqual(config.Dataset, loaded.Dataset);
            Assert.AreEqual(config.SpiralSamples, loaded.SpiralSamples);
            Assert.AreEqual(config.SpiralClasses, loaded.SpiralClasses);
            Assert.AreEqual(config.SpiralSeed, loaded.SpiralSeed);
            Assert.AreEqual(config.Difficulty, loaded.Difficulty);
            Assert.AreEqual(config.CustomPath, loaded.CustomPath);
            Assert.AreEqual(config.ValidationSplit, loaded.ValidationSplit);
            Assert.AreEqual(config.BatchSize, loaded.BatchSize);
            Assert.AreEqual(config.Epochs, loaded.Epochs);
            Assert.AreEqual(config.LearningRate, loaded.LearningRate);
            Assert.AreEqual(config.EarlyStop, loaded.EarlyStop);
            Assert.AreEqual(config.EarlyStopPatience, loaded.EarlyStopPatience);
            Assert.AreEqual(config.EarlyStopMinDelta, loaded.EarlyStopMinDelta);
            Assert.AreEqual(config.Optimizer, loaded.Optimizer);
            Assert.AreEqual(config.Loss, loaded.Loss);
            Assert.AreEqual(config.AdamBeta1, loaded.AdamBeta1);
            Assert.AreEqual(config.AdamBeta2, loaded.AdamBeta2);
            Assert.AreEqual(config.GradientClip, loaded.GradientClip);
            Assert.AreEqual(config.UseBatchArena, loaded.UseBatchArena);
            Assert.AreEqual(config.Regularization, loaded.Regularization);
            Assert.AreEqual(config.RegularizationLambda, loaded.RegularizationLambda);
            Assert.AreEqual(config.Scheduler, loaded.Scheduler);
            Assert.AreEqual(config.SchedulerDecayRate, loaded.SchedulerDecayRate);
            Assert.AreEqual(config.SchedulerDecaySteps, loaded.SchedulerDecaySteps);
            Assert.AreEqual(config.EnableCheckpointing, loaded.EnableCheckpointing);
            Assert.AreEqual(config.CheckpointDirectory, loaded.CheckpointDirectory);
            Assert.AreEqual(config.CheckpointInterval, loaded.CheckpointInterval);

            Assert.AreEqual(config.Layers.Count, loaded.Layers.Count);
            var originalLayer = config.Layers[0];
            var loadedLayer = loaded.Layers[0];
            Assert.AreEqual(originalLayer.Type, loadedLayer.Type);
            Assert.AreEqual(originalLayer.InputSize, loadedLayer.InputSize);
            Assert.AreEqual(originalLayer.OutputSize, loadedLayer.OutputSize);
            Assert.AreEqual(originalLayer.Activation, loadedLayer.Activation);
            Assert.AreEqual(originalLayer.Initializer, loadedLayer.Initializer);
            Assert.AreEqual(originalLayer.DropoutRate, loadedLayer.DropoutRate);
            Assert.AreEqual(originalLayer.Momentum, loadedLayer.Momentum);
            Assert.AreEqual(originalLayer.Epsilon, loadedLayer.Epsilon);
            Assert.AreEqual(originalLayer.KernelSize, loadedLayer.KernelSize);
            Assert.AreEqual(originalLayer.Stride, loadedLayer.Stride);
            Assert.AreEqual(originalLayer.Padding, loadedLayer.Padding);
        }
        finally
        {
            DeleteTempFile(path);
        }
    }

    [TestMethod]
    public void Save_WritesIndentedJson()
    {
        var path = CreateTempPath();
        try
        {
            RunConfigStore.Save(new UiRunConfig(), path);

            var json = File.ReadAllText(path);
            StringAssert.Contains(json, Environment.NewLine);
        }
        finally
        {
            DeleteTempFile(path);
        }
    }

    [TestMethod]
    public void Load_NullJson_ThrowsInvalidOperationException()
    {
        var path = CreateTempPath();
        try
        {
            File.WriteAllText(path, "null");

            Assert.ThrowsException<InvalidOperationException>(() => RunConfigStore.Load(path));
        }
        finally
        {
            DeleteTempFile(path);
        }
    }

    private static UiRunConfig CreateNonDefaultConfig() => new()
    {
        Dataset = "Custom (CSV)",
        SpiralSamples = 1234,
        SpiralClasses = 5,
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
        Layers =
        [
            new LayerRow("Conv2D", 1, 8, "Relu", "He", dropoutRate: 0.3f, momentum: 0.8f, epsilon: 0.0001f)
            {
                KernelSize = 5,
                Stride = 2,
                Padding = 3
            }
        ]
    };

    private static string CreateTempPath()
    {
        var dir = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return System.IO.Path.Combine(dir, "hyperai-run-config.json");
    }

    private static void DeleteTempFile(string path)
    {
        try
        {
            var dir = System.IO.Path.GetDirectoryName(path);
            if (dir != null && Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
        catch { }
    }
}
