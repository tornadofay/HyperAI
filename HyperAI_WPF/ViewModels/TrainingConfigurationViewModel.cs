using System.ComponentModel;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.ViewModels;

public sealed class TrainingConfigurationViewModel : INotifyPropertyChanged
{
    public IReadOnlyList<string> OptimizerOptions { get; } = ["Adam", "SGD"];
    public IReadOnlyList<string> LossOptions { get; } = ["CategoricalCrossEntropy", "BinaryCrossEntropy", "MeanSquaredError"];
    public IReadOnlyList<string> RegularizationOptions { get; } = ["None", "L1", "L2"];
    public IReadOnlyList<string> SchedulerOptions { get; } = ["None", "ExponentialDecay"];

    public event PropertyChangedEventHandler? PropertyChanged;
    void P(string n) => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(n));
    bool Set<T>(ref T field, T value, string name) { if (EqualityComparer<T>.Default.Equals(field, value)) return false; field = value; P(name); return true; }

    int _batchSize = 128; public int BatchSize { get => _batchSize; set => Set(ref _batchSize, value, nameof(BatchSize)); }
    int _epochs = 100; public int Epochs { get => _epochs; set => Set(ref _epochs, value, nameof(Epochs)); }
    float _learningRate = 0.01f; public float LearningRate { get => _learningRate; set => Set(ref _learningRate, value, nameof(LearningRate)); }
    bool _earlyStop = true; public bool EarlyStop { get => _earlyStop; set => Set(ref _earlyStop, value, nameof(EarlyStop)); }
    int _earlyStopPatience = 5; public int EarlyStopPatience { get => _earlyStopPatience; set => Set(ref _earlyStopPatience, value, nameof(EarlyStopPatience)); }
    float _earlyStopMinDelta = 0f; public float EarlyStopMinDelta { get => _earlyStopMinDelta; set => Set(ref _earlyStopMinDelta, value, nameof(EarlyStopMinDelta)); }
    string _optimizer = "Adam"; public string Optimizer { get => _optimizer; set { if (Set(ref _optimizer, value ?? "Adam", nameof(Optimizer))) { P(nameof(IsAdamSelected)); } } }
    public bool IsAdamSelected => Optimizer == "Adam";
    string _loss = "CategoricalCrossEntropy"; public string Loss { get => _loss; set => Set(ref _loss, value ?? "CategoricalCrossEntropy", nameof(Loss)); }
    float _adamBeta1 = 0.9f; public float AdamBeta1 { get => _adamBeta1; set => Set(ref _adamBeta1, value, nameof(AdamBeta1)); }
    float _adamBeta2 = 0.999f; public float AdamBeta2 { get => _adamBeta2; set => Set(ref _adamBeta2, value, nameof(AdamBeta2)); }
    float _gradientClip = 1.0f; public float GradientClip { get => _gradientClip; set => Set(ref _gradientClip, value, nameof(GradientClip)); }
    bool _useBatchArena = true; public bool UseBatchArena { get => _useBatchArena; set => Set(ref _useBatchArena, value, nameof(UseBatchArena)); }
    string _regularization = "None"; public string Regularization { get => _regularization; set { if (Set(ref _regularization, value ?? "None", nameof(Regularization))) P(nameof(IsRegularizationEnabled)); } }
    public bool IsRegularizationEnabled => Regularization != "None";
    float _regularizationLambda = 0.0001f; public float RegularizationLambda { get => _regularizationLambda; set => Set(ref _regularizationLambda, value, nameof(RegularizationLambda)); }
    string _scheduler = "None"; public string Scheduler { get => _scheduler; set { if (Set(ref _scheduler, value ?? "None", nameof(Scheduler))) P(nameof(IsSchedulerEnabled)); } }
    public bool IsSchedulerEnabled => Scheduler != "None";
    float _schedulerDecayRate = 0.95f; public float SchedulerDecayRate { get => _schedulerDecayRate; set => Set(ref _schedulerDecayRate, value, nameof(SchedulerDecayRate)); }
    int _schedulerDecaySteps = 10; public int SchedulerDecaySteps { get => _schedulerDecaySteps; set => Set(ref _schedulerDecaySteps, value, nameof(SchedulerDecaySteps)); }
    bool _enableCheckpointing = false; public bool EnableCheckpointing { get => _enableCheckpointing; set => Set(ref _enableCheckpointing, value, nameof(EnableCheckpointing)); }
    string _checkpointDirectory = "checkpoints"; public string CheckpointDirectory { get => _checkpointDirectory; set => Set(ref _checkpointDirectory, value ?? "checkpoints", nameof(CheckpointDirectory)); }
    int _checkpointInterval = 10; public int CheckpointInterval { get => _checkpointInterval; set => Set(ref _checkpointInterval, value, nameof(CheckpointInterval)); }

    public UiRunConfig Capture(RunConfigCapture input, IEnumerable<LayerRow> layers)
        => RunConfigMapper.Capture(input, layers);

    public RunConfigRestorePlan CreateRestorePlan(UiRunConfig config)
        => RunConfigMapper.CreateRestorePlan(config);

    public void SaveConfig(UiRunConfig config, string path)
        => RunConfigStore.Save(config, path);

    public void ApplyNamedPreset(NamedNetworkPreset preset)
    {
        Epochs = preset.Epochs;
        BatchSize = preset.BatchSize;
        LearningRate = preset.LearningRate;
        Loss = preset.Loss;
        Optimizer = preset.Optimizer;
        EarlyStop = preset.EarlyStop;
        EarlyStopPatience = preset.EarlyStopPatience;
        EarlyStopMinDelta = preset.EarlyStopMinDelta;
    }

    public void ApplyDatasetPreset(DatasetPreset preset)
    {
        BatchSize = preset.BatchSize;
        Epochs = preset.Epochs;
        LearningRate = preset.LearningRate;
        Loss = preset.Loss;
        Optimizer = preset.Optimizer;
        EarlyStop = preset.EarlyStop;
        if (preset.EarlyStopPatience is int patience) EarlyStopPatience = patience;
        if (preset.EarlyStopMinDelta is float minDelta) EarlyStopMinDelta = minDelta;
    }

    public UiRunConfig LoadConfig(string path)
        => RunConfigStore.Load(path);

    public void Apply(UiRunConfig config, DatasetViewModel dataset, Action<IReadOnlyList<LayerRow>> replaceLayers, Action<string> applyDatasetDefaults)
    {
        var restore = CreateRestorePlan(config);

        // Dataset identity and parameters first, then custom path, then training values.
        dataset.SelectedDataset = restore.Dataset;
        dataset.Difficulty = restore.Difficulty;
        ApplyDatasetValues(dataset, restore);
        dataset.CustomPath = restore.CustomPath;
        ApplyTrainingValues(restore);

        replaceLayers(restore.Layers);
        applyDatasetDefaults(restore.Dataset);

        // ApplyDatasetDefaults may override saved values; restore them.
        ApplyDatasetValues(dataset, restore);
        ApplyTrainingValues(restore);
    }

    private static void ApplyDatasetValues(DatasetViewModel dataset, RunConfigRestorePlan restore)
    {
        dataset.SpiralSamples = restore.SpiralSamples;
        dataset.SpiralClasses = restore.SpiralClasses;
        dataset.SpiralSeed = restore.SpiralSeed;
        dataset.ValidationSplit = restore.ValidationSplit;
    }

    private void ApplyTrainingValues(RunConfigRestorePlan restore)
    {
        BatchSize = restore.BatchSize;
        Epochs = restore.Epochs;
        LearningRate = restore.LearningRate;
        EarlyStop = restore.EarlyStop;
        EarlyStopPatience = restore.EarlyStopPatience;
        EarlyStopMinDelta = restore.EarlyStopMinDelta;
        Optimizer = restore.Optimizer ?? "Adam";
        Loss = restore.Loss ?? "CategoricalCrossEntropy";
        GradientClip = restore.GradientClip;
        AdamBeta1 = restore.AdamBeta1;
        AdamBeta2 = restore.AdamBeta2;
        Regularization = restore.Regularization;
        RegularizationLambda = restore.RegularizationLambda;
        Scheduler = restore.Scheduler;
        SchedulerDecayRate = restore.SchedulerDecayRate;
        SchedulerDecaySteps = restore.SchedulerDecaySteps;
        UseBatchArena = restore.UseBatchArena;
        EnableCheckpointing = restore.EnableCheckpointing;
        CheckpointDirectory = restore.CheckpointDirectory;
        CheckpointInterval = restore.CheckpointInterval;
    }
}

