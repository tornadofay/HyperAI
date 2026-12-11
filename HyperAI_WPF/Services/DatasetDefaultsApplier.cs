using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Services;

/// <summary>
/// Applies per-dataset defaults to the dataset and training view models.
/// </summary>
public static class DatasetDefaultsApplier
{
    public static void Apply(DatasetViewModel dataset, TrainingConfigurationViewModel training, string datasetName)
    {
        var defaults = dataset.CreateDefaults(
            datasetName,
            dataset.SpiralClasses <= 0 ? (datasetName == "Pinwheel" ? 5 : 2) : dataset.SpiralClasses,
            dataset.SpiralSamples);

        dataset.DifficultyEnabled = defaults.DifficultyEnabled;
        dataset.SeedEnabled = defaults.SeedEnabled;
        dataset.ValidationSplitEnabled = defaults.ValidationSplitEnabled;
        dataset.SamplesEnabled = defaults.SamplesEnabled;
        dataset.ClassesEnabled = defaults.ClassesEnabled;

        training.Loss = defaults.Loss;
        training.BatchSize = defaults.BatchSize;
        training.Epochs = defaults.Epochs;
        training.LearningRate = defaults.LearningRate;

        if (defaults.SpiralClasses is int classes) dataset.SpiralClasses = classes;
        if (defaults.SpiralSamples is int samples) dataset.SpiralSamples = samples;
    }
}
