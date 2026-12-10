using HyperAI_WPF.Models;

namespace HyperAI_WPF.Services;

public static class RunConfigMapper
{
    public static UiRunConfig Capture(RunConfigCapture input, IEnumerable<LayerRow> layers)
    {
        var patience = input.EarlyStopPatience;
        var checkpointInterval = input.CheckpointInterval;
        var checkpointDirectory = input.CheckpointDirectory?.Trim() ?? "checkpoints";

        return new UiRunConfig
        {
            Dataset = input.Dataset ?? "Spiral",
            Difficulty = input.Difficulty ?? "Medium",
            Loss = input.Loss ?? "CategoricalCrossEntropy",
            Optimizer = input.Optimizer ?? "Adam",
            LearningRate = input.LearningRate <= 0 ? 0.01f : input.LearningRate,
            Epochs = Math.Max(1, input.Epochs),
            BatchSize = Math.Max(1, input.BatchSize),
            EarlyStop = input.EarlyStop,
            EarlyStopPatience = Math.Max(1, patience <= 0 ? 5 : patience),
            EarlyStopMinDelta = Math.Max(0f, input.EarlyStopMinDelta),
            GradientClip = input.GradientClip < 0 ? 0f : input.GradientClip,
            AdamBeta1 = input.AdamBeta1 <= 0 ? 0.9f : input.AdamBeta1,
            AdamBeta2 = input.AdamBeta2 <= 0 ? 0.999f : input.AdamBeta2,
            Regularization = input.Regularization ?? "None",
            RegularizationLambda = input.RegularizationLambda <= 0 ? 0.0001f : input.RegularizationLambda,
            Scheduler = input.Scheduler ?? "None",
            SchedulerDecayRate = input.SchedulerDecayRate <= 0 ? 0.95f : input.SchedulerDecayRate,
            SchedulerDecaySteps = Math.Max(1, input.SchedulerDecaySteps <= 0 ? 10 : input.SchedulerDecaySteps),
            UseBatchArena = input.UseBatchArena,
            EnableCheckpointing = input.EnableCheckpointing,
            CheckpointDirectory = checkpointDirectory,
            CheckpointInterval = Math.Max(1, checkpointInterval <= 0 ? 10 : checkpointInterval),
            SpiralSamples = Math.Max(10, input.SpiralSamples),
            SpiralClasses = Math.Max(2, input.SpiralClasses),
            SpiralSeed = input.SpiralSeed,
            ValidationSplit = (input.ValidationSplit <= 0 || input.ValidationSplit >= 0.9f) ? 0.2f : input.ValidationSplit,
            CustomPath = input.CustomPath?.Trim() ?? "",
            Layers = layers.Select(l => NetworkLayoutService.CopyLayerRow(l)).ToList()
        };
    }

    public static RunConfigRestorePlan CreateRestorePlan(UiRunConfig cfg)
    {
        return new RunConfigRestorePlan
        {
            Dataset = cfg.Dataset ?? "Spiral",
            Difficulty = string.IsNullOrWhiteSpace(cfg.Difficulty) ? "Medium" : cfg.Difficulty,
            SpiralSamples = cfg.SpiralSamples,
            SpiralClasses = cfg.SpiralClasses,
            SpiralSeed = cfg.SpiralSeed,
            ValidationSplit = cfg.ValidationSplit,
            CustomPath = cfg.CustomPath ?? "",
            BatchSize = cfg.BatchSize,
            Epochs = cfg.Epochs,
            LearningRate = cfg.LearningRate,
            EarlyStop = cfg.EarlyStop,
            EarlyStopPatience = Math.Max(1, cfg.EarlyStopPatience),
            EarlyStopMinDelta = Math.Max(0f, cfg.EarlyStopMinDelta),
            Optimizer = cfg.Optimizer,
            Loss = cfg.Loss,
            GradientClip = cfg.GradientClip,
            AdamBeta1 = cfg.AdamBeta1,
            AdamBeta2 = cfg.AdamBeta2,
            Regularization = string.IsNullOrWhiteSpace(cfg.Regularization) ? "None" : cfg.Regularization,
            RegularizationLambda = cfg.RegularizationLambda,
            Scheduler = string.IsNullOrWhiteSpace(cfg.Scheduler) ? "None" : cfg.Scheduler,
            SchedulerDecayRate = cfg.SchedulerDecayRate,
            SchedulerDecaySteps = Math.Max(1, cfg.SchedulerDecaySteps),
            UseBatchArena = cfg.UseBatchArena,
            EnableCheckpointing = cfg.EnableCheckpointing,
            CheckpointDirectory = string.IsNullOrWhiteSpace(cfg.CheckpointDirectory) ? "checkpoints" : cfg.CheckpointDirectory,
            CheckpointInterval = Math.Max(1, cfg.CheckpointInterval),
            Layers = cfg.Layers == null ? [] : cfg.Layers.Select(l => NetworkLayoutService.CopyLayerRow(l)).ToList()
        };
    }
}

public sealed record RunConfigCapture
{
    public string? Dataset { get; init; }
    public int SpiralSamples { get; init; }
    public int SpiralClasses { get; init; }
    public int SpiralSeed { get; init; }
    public string? Difficulty { get; init; }
    public string? CustomPath { get; init; }
    public float ValidationSplit { get; init; }
    public int BatchSize { get; init; }
    public int Epochs { get; init; }
    public float LearningRate { get; init; }
    public bool EarlyStop { get; init; }
    public int EarlyStopPatience { get; init; }
    public float EarlyStopMinDelta { get; init; }
    public string? Optimizer { get; init; }
    public string? Loss { get; init; }
    public float AdamBeta1 { get; init; }
    public float AdamBeta2 { get; init; }
    public float GradientClip { get; init; }
    public bool UseBatchArena { get; init; }
    public string? Regularization { get; init; }
    public float RegularizationLambda { get; init; }
    public string? Scheduler { get; init; }
    public float SchedulerDecayRate { get; init; }
    public int SchedulerDecaySteps { get; init; }
    public bool EnableCheckpointing { get; init; }
    public string? CheckpointDirectory { get; init; }
    public int CheckpointInterval { get; init; }
}

public sealed record RunConfigRestorePlan
{
    public string Dataset { get; init; } = "Spiral";
    public string Difficulty { get; init; } = "Medium";
    public int SpiralSamples { get; init; }
    public int SpiralClasses { get; init; }
    public int SpiralSeed { get; init; }
    public float ValidationSplit { get; init; }
    public string CustomPath { get; init; } = "";
    public int BatchSize { get; init; }
    public int Epochs { get; init; }
    public float LearningRate { get; init; }
    public bool EarlyStop { get; init; }
    public int EarlyStopPatience { get; init; }
    public float EarlyStopMinDelta { get; init; }
    public string? Optimizer { get; init; }
    public string? Loss { get; init; }
    public float GradientClip { get; init; }
    public float AdamBeta1 { get; init; }
    public float AdamBeta2 { get; init; }
    public string Regularization { get; init; } = "None";
    public float RegularizationLambda { get; init; }
    public string Scheduler { get; init; } = "None";
    public float SchedulerDecayRate { get; init; }
    public int SchedulerDecaySteps { get; init; }
    public bool UseBatchArena { get; init; }
    public bool EnableCheckpointing { get; init; }
    public string CheckpointDirectory { get; init; } = "checkpoints";
    public int CheckpointInterval { get; init; }
    public List<LayerRow> Layers { get; init; } = [];
}