namespace HyperAI_WPF.ViewModels;

public sealed class ResetDefaultsViewModel
{
    public static ResetDefaultsPlan CreatePlan() => new();

    public static void Apply(
        DatasetViewModel dataset,
        TrainingConfigurationViewModel training,
        Action<string> loadPreset,
        Action<string> applyDatasetDefaults,
        Action updateConfigValidation)
    {
        var plan = CreatePlan();

        dataset.SelectedDataset = plan.Dataset;
        dataset.Difficulty = plan.Difficulty;
        dataset.SpiralSeed = plan.SpiralSeed;
        dataset.ValidationSplit = plan.ValidationSplit;
        training.BatchSize = plan.BatchSize;
        training.Epochs = plan.Epochs;
        training.LearningRate = plan.LearningRate;
        training.GradientClip = plan.GradientClip;
        training.AdamBeta1 = plan.AdamBeta1;
        training.AdamBeta2 = plan.AdamBeta2;
        training.Optimizer = plan.Optimizer;
        training.Loss = plan.Loss;
        training.EarlyStop = plan.EarlyStop;
        training.EarlyStopPatience = plan.EarlyStopPatience;
        training.EarlyStopMinDelta = plan.EarlyStopMinDelta;
        training.Regularization = plan.Regularization;
        training.RegularizationLambda = plan.RegularizationLambda;
        training.Scheduler = plan.Scheduler;
        training.SchedulerDecayRate = plan.SchedulerDecayRate;
        training.SchedulerDecaySteps = plan.SchedulerDecaySteps;
        training.UseBatchArena = plan.UseBatchArena;
        training.EnableCheckpointing = plan.EnableCheckpointing;
        training.CheckpointDirectory = plan.CheckpointDirectory;
        training.CheckpointInterval = plan.CheckpointInterval;

        loadPreset(plan.Dataset);
        applyDatasetDefaults(plan.Dataset);
        updateConfigValidation();
    }
}

public sealed record ResetDefaultsPlan
{
    public string Dataset { get; init; } = "Spiral";
    public string Difficulty { get; init; } = "Medium";
    public int SpiralSeed { get; init; } = 42;
    public float ValidationSplit { get; init; } = 0.2f;
    public int BatchSize { get; init; } = 128;
    public int Epochs { get; init; } = 100;
    public float LearningRate { get; init; } = 0.01f;
    public float GradientClip { get; init; } = 1.0f;
    public float AdamBeta1 { get; init; } = 0.9f;
    public float AdamBeta2 { get; init; } = 0.999f;
    public string Optimizer { get; init; } = "Adam";
    public string Loss { get; init; } = "CategoricalCrossEntropy";
    public bool EarlyStop { get; init; } = true;
    public int EarlyStopPatience { get; init; } = 5;
    public float EarlyStopMinDelta { get; init; } = 0f;
    public string Regularization { get; init; } = "None";
    public float RegularizationLambda { get; init; } = 0.0001f;
    public string Scheduler { get; init; } = "None";
    public float SchedulerDecayRate { get; init; } = 0.95f;
    public int SchedulerDecaySteps { get; init; } = 10;
    public bool UseBatchArena { get; init; } = true;
    public bool EnableCheckpointing { get; init; } = false;
    public string CheckpointDirectory { get; init; } = "checkpoints";
    public int CheckpointInterval { get; init; } = 10;
}

