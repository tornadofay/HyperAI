using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Services;

/// <summary>
/// Single entry point for applying recommended presets and per-dataset defaults.
/// Dataset selection, startup, reset defaults, and the network preset workflow all use this service.
/// </summary>
public sealed class PresetApplicationService
{
    private readonly NetworkViewModel _network;
    private readonly DatasetViewModel _dataset;
    private readonly TrainingConfigurationViewModel _training;

    public PresetApplicationService(
        NetworkViewModel network,
        DatasetViewModel dataset,
        TrainingConfigurationViewModel training)
    {
        _network = network;
        _dataset = dataset;
        _training = training;
    }

    /// <summary>
    /// Applies the recommended network and training preset for a dataset, then its dataset defaults.
    /// This is the shared behavior for reset defaults and the "Recommended (Auto)" preset.
    /// </summary>
    public void ApplyRecommendedPreset(string dataset)
    {
        ApplyDatasetPreset(dataset);
        ApplyDatasetDefaults(dataset);
    }

    /// <summary>
    /// Applies the recommended network and training preset without changing the dataset defaults.
    /// </summary>
    public void ApplyDatasetPreset(string dataset)
    {
        int fallbackClasses = dataset == "Pinwheel" ? 5 : 3;
        int classes = _dataset.SpiralClasses <= 0 ? fallbackClasses : _dataset.SpiralClasses;

        var preset = _network.ApplyDatasetPreset(dataset, classes);
        _training.ApplyDatasetPreset(preset);
    }

    /// <summary>
    /// Applies the per-dataset enable flags and training defaults without replacing the network.
    /// </summary>
    public void ApplyDatasetDefaults(string dataset)
    {
        int currentClasses = _dataset.SpiralClasses;
        if (dataset == DrawnDatasetStore.DatasetName)
            currentClasses = Math.Max(2, DrawnDatasetStore.GetClassCount());

        var defaults = _dataset.CreateDefaults(
            dataset,
            currentClasses <= 0 ? (dataset == "Pinwheel" ? 5 : 2) : currentClasses,
            _dataset.SpiralSamples);

        _dataset.DifficultyEnabled = defaults.DifficultyEnabled;
        _dataset.SeedEnabled = defaults.SeedEnabled;
        _dataset.ValidationSplitEnabled = defaults.ValidationSplitEnabled;
        _dataset.SamplesEnabled = defaults.SamplesEnabled;
        _dataset.ClassesEnabled = defaults.ClassesEnabled;

        _training.Loss = defaults.Loss;
        _training.BatchSize = defaults.BatchSize;
        _training.Epochs = defaults.Epochs;
        _training.LearningRate = defaults.LearningRate;

        if (defaults.SpiralClasses is int classes) _dataset.SpiralClasses = classes;
        if (defaults.SpiralSamples is int samples) _dataset.SpiralSamples = samples;
    }

    /// <summary>
    /// Applies the follow-up work for a network preset that has already replaced the layers.
    /// </summary>
    public void ApplyPresetFollowUp(NetworkPresetApplication application)
    {
        switch (application.FollowUp)
        {
            case NetworkPresetFollowUp.NamedNetworkPreset when application.NamedPreset != null:
                _training.ApplyNamedPreset(application.NamedPreset);
                break;

            case NetworkPresetFollowUp.DatasetDefaults:
                ApplyDatasetDefaults(_dataset.SelectedDataset);
                break;
        }
    }

    public void AttachNetworkPresetWorkflow(Action<string> setStatus)
    {
        _network.PresetApplied = application =>
        {
            ApplyPresetFollowUp(application);
            setStatus(application.Status);
        };
    }

    /// <summary>
    /// Restores the application's documented defaults through the same preset path used at startup.
    /// </summary>
    public void ResetToDefaults()
    {
        var plan = ResetDefaultsPlan.Create();

        _dataset.SelectedDataset = plan.Dataset;
        _dataset.Difficulty = plan.Difficulty;
        _dataset.SpiralSeed = plan.SpiralSeed;
        _dataset.ValidationSplit = plan.ValidationSplit;

        ApplyRecommendedPreset(plan.Dataset);

        // Batch/epochs/learning rate/loss/optimizer/early stop come from the preset + dataset defaults.
        _training.GradientClip = plan.GradientClip;
        _training.AdamBeta1 = plan.AdamBeta1;
        _training.AdamBeta2 = plan.AdamBeta2;
        _training.Regularization = plan.Regularization;
        _training.RegularizationLambda = plan.RegularizationLambda;
        _training.Scheduler = plan.Scheduler;
        _training.SchedulerDecayRate = plan.SchedulerDecayRate;
        _training.SchedulerDecaySteps = plan.SchedulerDecaySteps;
        _training.UseBatchArena = plan.UseBatchArena;
        _training.EnableCheckpointing = plan.EnableCheckpointing;
        _training.CheckpointDirectory = plan.CheckpointDirectory;
        _training.CheckpointInterval = plan.CheckpointInterval;
    }
}
