namespace HyperAI_WPF.ViewModels;

public sealed record ResetDefaultsPlan
{
    public static ResetDefaultsPlan Create() => new();

    public string Dataset { get; init; } = "Spiral";
    public string Difficulty { get; init; } = "Medium";
    public int SpiralSeed { get; init; } = 42;
    public float ValidationSplit { get; init; } = 0.2f;
    public float GradientClip { get; init; } = 1.0f;
    public float AdamBeta1 { get; init; } = 0.9f;
    public float AdamBeta2 { get; init; } = 0.999f;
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
