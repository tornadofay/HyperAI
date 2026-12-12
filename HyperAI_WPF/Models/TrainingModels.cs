namespace HyperAI_WPF.Models;

public sealed class LayerRow
{
    public string Type { get; set; } = "Dense";
    public int InputSize { get; set; }
    public int OutputSize { get; set; }
    public string Activation { get; set; } = "Relu";
    public string Initializer { get; set; } = "He";
    public float DropoutRate { get; set; } = 0.2f;
    public float Momentum { get; set; } = 0.9f;
    public float Epsilon { get; set; } = 0.00001f;
    public int KernelSize { get; set; } = 3;
    public int Stride { get; set; } = 1;
    public int Padding { get; set; } = 0;

    public LayerRow() { }
    public LayerRow(string type, int inputSize, int outputSize, string activation, string initializer, float dropoutRate = 0.2f, float momentum = 0.9f, float epsilon = 0.00001f)
    { Type = type; InputSize = inputSize; OutputSize = outputSize; Activation = activation; Initializer = initializer; DropoutRate = dropoutRate; Momentum = momentum; Epsilon = epsilon; }

    public string ParamSummary => Type switch
    {
        "BatchNorm" => $"momentum={Momentum:0.###}, eps={Epsilon:0.#####}",
        "Dropout" => $"rate={DropoutRate:0.###}",
        "Conv2D" => $"k={KernelSize}, s={Stride}, p={Padding}",
        "Flatten" => "reshape to [N, features]",
        _ => ""
    };
}

public sealed class LogRow
{
    public string Time { get; set; } = "";
    public string Level { get; set; } = "";
    public string Category { get; set; } = "";
    public string Scopes { get; set; } = "";
    public string Message { get; set; } = "";
}

public sealed class UiRunConfig
{
    /// <summary>
    /// Network weights to load before training starts. Runtime-only: saved configs
    /// keep the dataset/network/training choices, not machine-specific weight paths.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public string? InitialNetworkFile { get; set; }

    /// <summary>Where the trained weights are written. Runtime-only.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public string? SaveNetworkFile { get; set; }

    public string Dataset { get; set; } = "Spiral";
    public int SpiralSamples { get; set; } = 1000;
    public int SpiralClasses { get; set; } = 3;
    public int SpiralSeed { get; set; } = 42;
    public string Difficulty { get; set; } = "Medium";
    public string CustomPath { get; set; } = "";
    public float ValidationSplit { get; set; } = 0.2f;

    public int BatchSize { get; set; } = 128;
    public int Epochs { get; set; } = 100;
    public float LearningRate { get; set; } = 0.01f;
    public bool EarlyStop { get; set; } = true;
    public int EarlyStopPatience { get; set; } = 5;
    public float EarlyStopMinDelta { get; set; } = 0.0f;
    public string Optimizer { get; set; } = "Adam";
    public string Loss { get; set; } = "CategoricalCrossEntropy";

    // Optimizer
    public float AdamBeta1 { get; set; } = 0.9f;
    public float AdamBeta2 { get; set; } = 0.999f;

    // Training controls
    public float GradientClip { get; set; } = 1.0f;
    public bool UseBatchArena { get; set; } = true;

    // Regularization
    public string Regularization { get; set; } = "None";
    public float RegularizationLambda { get; set; } = 0.0001f;

    // Scheduler
    public string Scheduler { get; set; } = "None";
    public float SchedulerDecayRate { get; set; } = 0.95f;
    public int SchedulerDecaySteps { get; set; } = 10;

    // Checkpointing
    public bool EnableCheckpointing { get; set; } = false;
    public string CheckpointDirectory { get; set; } = "checkpoints";
    public int CheckpointInterval { get; set; } = 10;

    public System.Collections.Generic.List<LayerRow> Layers { get; set; } = new();
}

public enum RunState { Idle, Running, Cancelling, Completed, Cancelled, Failed }

public sealed record ProgressInfo(int Epoch, int TotalEpochs, int Batch, int TotalBatches, float Loss, float TrainLoss = 0f, float LearningRate = 0f, double EpochSeconds = 0d, bool HasValidation = true, double SamplesPerSecond = 0d, float BestValidationLoss = 0f, PredictionSnapshot? Snapshot = null);
public sealed record ScatterPoint(double X, double Y, int Label, int Predicted);
public sealed record PredictionSnapshot(int Epoch, System.Collections.Generic.List<ScatterPoint> Points);
public sealed record RunResult(float ValidationLoss, float Accuracy, string Summary, System.Collections.Generic.List<ScatterPoint> Predictions, bool EarlyStopped = false, int CompletedEpochs = 0, System.Collections.Generic.List<PredictionSnapshot>? Snapshots = null);

public sealed class RunHistoryRow
{
    public string Time { get; set; } = "";
    public string Dataset { get; set; } = "";
    public string Status { get; set; } = "";
    public string ValLoss { get; set; } = "";
    public string Accuracy { get; set; } = "";
    public int Epochs { get; set; }
    public int BatchSize { get; set; }
    public string LearningRate { get; set; } = "";
    public string Note { get; set; } = "";

    /// <summary>Full dataset, layer structure, and training settings used by the run.</summary>
    public UiRunConfig? Config { get; set; }

    /// <summary>
    /// Saved weights, relative to the history folder when possible. Null when the
    /// run failed before producing a network.
    /// </summary>
    public string? NetworkFile { get; set; }
}

