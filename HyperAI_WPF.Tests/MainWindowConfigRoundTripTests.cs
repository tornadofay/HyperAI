using System.Reflection;
using System.Runtime.ExceptionServices;
using System.Windows;
using HyperAI_WPF;
using HyperAI_WPF.Models;

namespace HyperAI_WPF.Tests;

[TestClass]
[DoNotParallelize]
public sealed class MainWindowConfigRoundTripTests
{
    [TestMethod]
    public void ApplyUiConfig_ThenCaptureUiConfig_RestoresEveryFieldAndLayer()
    {
        RunOnSta(() =>
        {
            var window = CreateInitializedWindow();
            var cfg = CreateValidConfig();

            InvokePrivate(window, "ApplyUiConfig", cfg);
            var actual = (UiRunConfig)InvokePrivate(window, "CaptureUiConfig")!;

            Assert.AreEqual(cfg.Dataset, actual.Dataset);
            Assert.AreEqual(cfg.SpiralSamples, actual.SpiralSamples);
            Assert.AreEqual(cfg.SpiralClasses, actual.SpiralClasses);
            Assert.AreEqual(cfg.SpiralSeed, actual.SpiralSeed);
            Assert.AreEqual(cfg.Difficulty, actual.Difficulty);
            Assert.AreEqual(cfg.CustomPath, actual.CustomPath);
            Assert.AreEqual(cfg.ValidationSplit, actual.ValidationSplit);
            Assert.AreEqual(cfg.BatchSize, actual.BatchSize);
            Assert.AreEqual(cfg.Epochs, actual.Epochs);
            Assert.AreEqual(cfg.LearningRate, actual.LearningRate);
            Assert.AreEqual(cfg.EarlyStop, actual.EarlyStop);
            Assert.AreEqual(cfg.EarlyStopPatience, actual.EarlyStopPatience);
            Assert.AreEqual(cfg.EarlyStopMinDelta, actual.EarlyStopMinDelta);
            Assert.AreEqual(cfg.Optimizer, actual.Optimizer);
            Assert.AreEqual(cfg.Loss, actual.Loss);
            Assert.AreEqual(cfg.AdamBeta1, actual.AdamBeta1);
            Assert.AreEqual(cfg.AdamBeta2, actual.AdamBeta2);
            Assert.AreEqual(cfg.GradientClip, actual.GradientClip);
            Assert.AreEqual(cfg.UseBatchArena, actual.UseBatchArena);
            Assert.AreEqual(cfg.Regularization, actual.Regularization);
            Assert.AreEqual(cfg.RegularizationLambda, actual.RegularizationLambda);
            Assert.AreEqual(cfg.Scheduler, actual.Scheduler);
            Assert.AreEqual(cfg.SchedulerDecayRate, actual.SchedulerDecayRate);
            Assert.AreEqual(cfg.SchedulerDecaySteps, actual.SchedulerDecaySteps);
            Assert.AreEqual(cfg.EnableCheckpointing, actual.EnableCheckpointing);
            Assert.AreEqual(cfg.CheckpointDirectory, actual.CheckpointDirectory);
            Assert.AreEqual(cfg.CheckpointInterval, actual.CheckpointInterval);
            Assert.AreEqual(cfg.Layers.Count, actual.Layers.Count);
            AssertLayerEquals(cfg.Layers[0], actual.Layers[0]);
        });
    }

    [TestMethod]
    public void ApplyUiConfig_MissingOptionalSavedValues_UsesOriginalRestoreFallbacks()
    {
        RunOnSta(() =>
        {
            var window = CreateInitializedWindow();
            var cfg = CreateValidConfig();
            cfg.Difficulty = "";
            cfg.CustomPath = null!;
            cfg.Regularization = "";
            cfg.Scheduler = "";
            cfg.CheckpointDirectory = "";
            cfg.Dataset = null!;

            InvokePrivate(window, "ApplyUiConfig", cfg);
            var actual = (UiRunConfig)InvokePrivate(window, "CaptureUiConfig")!;

            Assert.AreEqual("Spiral", actual.Dataset);
            Assert.AreEqual("Medium", actual.Difficulty);
            Assert.AreEqual("", actual.CustomPath);
            Assert.AreEqual("None", actual.Regularization);
            Assert.AreEqual("None", actual.Scheduler);
            Assert.AreEqual("checkpoints", actual.CheckpointDirectory);
        });
    }

    private static MainWindow CreateInitializedWindow()
    {
        if (Application.Current == null) _ = new Application();
        return new MainWindow();
    }

    private static object? InvokePrivate(MainWindow window, string methodName, params object?[] args)
    {
        try
        {
            var method = typeof(MainWindow).GetMethod(methodName, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"Method {methodName} not found.");
            return method.Invoke(window, args);
        }
        catch (TargetInvocationException ex) when (ex.InnerException != null)
        {
            ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
            throw;
        }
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

    private static void RunOnSta(Action action)
    {
        var previousLocalAppData = Environment.GetEnvironmentVariable("LOCALAPPDATA");
        var temporaryLocalAppData = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
        System.IO.Directory.CreateDirectory(temporaryLocalAppData);
        Environment.SetEnvironmentVariable("LOCALAPPDATA", temporaryLocalAppData);

        Exception? error = null;
        var thread = new Thread(() =>
        {
            try { action(); }
            catch (Exception ex) { error = ex; }
        });
        thread.SetApartmentState(ApartmentState.STA);

        try
        {
            thread.Start();
            thread.Join();
        }
        finally
        {
            Environment.SetEnvironmentVariable("LOCALAPPDATA", previousLocalAppData);
            try { System.IO.Directory.Delete(temporaryLocalAppData, recursive: true); } catch { }
        }

        if (error != null) ExceptionDispatchInfo.Capture(error).Throw();
    }
}
