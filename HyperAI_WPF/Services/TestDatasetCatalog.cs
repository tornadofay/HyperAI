using HyperAI_WPF.Models;

namespace HyperAI_WPF.Services;

/// <summary>
/// The datasets the Test tab can compare a trained 2D network against, plus the
/// rules that keep the test dataset's label space aligned with the network output.
/// </summary>
public static class TestDatasetCatalog
{
    public static readonly string[] Datasets =
    [
        "XOR",
        "Noisy XOR",
        "Spiral",
        "Circles",
        "Moons",
        "Gaussian Blobs",
        "Concentric Rings",
        "Checkerboard",
        "Pinwheel",
        DrawnDatasetStore.DatasetName,
        "Custom (CSV)"
    ];

    public static int NetworkOutputWidth(UiRunConfig network)
        => network.Layers.Count == 0 ? 0 : Math.Max(1, network.Layers[^1].OutputSize);

    public static int NetworkClassCount(UiRunConfig network)
    {
        int width = NetworkOutputWidth(network);
        return width <= 1 ? 2 : width;
    }

    public static bool IsFixedTwoClass(string dataset)
        => dataset is "XOR" or "Noisy XOR" or "Circles" or "Moons" or "Checkerboard";

    /// <summary>Class count used for the test dataset's labels.</summary>
    public static int ResolveClassCount(string dataset, UiRunConfig network)
    {
        int classes = NetworkClassCount(network);
        return dataset switch
        {
            "XOR" or "Noisy XOR" or "Circles" or "Moons" or "Checkerboard" => 2,
            DrawnDatasetStore.DatasetName => Math.Max(2, DrawnDatasetStore.GetClassCount()),
            "Pinwheel" => Math.Max(3, classes),
            _ => Math.Max(2, classes)
        };
    }

    /// <summary>Returns why the current network cannot be tested on a dataset, or null.</summary>
    public static string? Validate(string dataset, UiRunConfig network)
    {
        if (network.Layers.Count == 0) return "Add layers to the network first.";

        var input = network.Layers[0];
        bool tabularCustom = dataset == "Custom (CSV)";
        if (!tabularCustom && (input.Type is "Conv2D" or "Flatten" || input.InputSize != 2))
            return "The Test tab compares 2D feature datasets, but the current network does not expect 2 input features.";

        int classes = NetworkClassCount(network);
        if (IsFixedTwoClass(dataset) && classes != 2)
            return $"{dataset} has 2 classes, but the current network outputs {classes} classes.";

        if (dataset == "Pinwheel" && classes < 3)
            return "Pinwheel has at least 3 classes, so it cannot be tested with a 2-class network.";

        if (dataset == DrawnDatasetStore.DatasetName)
        {
            if (!DrawnDatasetStore.Exists())
                return "The drawn dataset is empty. Draw and save points first.";

            int drawn = Math.Max(2, DrawnDatasetStore.GetClassCount());
            if (drawn != classes)
                return $"The drawn dataset has {drawn} classes, but the current network outputs {classes} classes.";
        }

        return null;
    }

    /// <summary>
    /// Copies the current network (layers and training settings) and swaps in the
    /// selected test dataset. The loss and class count follow the network output head.
    /// </summary>
    public static UiRunConfig CreateTestConfig(
        UiRunConfig network,
        string dataset,
        int samples,
        int seed,
        string difficulty,
        string customPath)
    {
        var config = Clone(network);
        config.Dataset = dataset;
        config.SpiralSamples = Math.Max(10, samples);
        config.SpiralSeed = seed;
        config.Difficulty = string.IsNullOrWhiteSpace(difficulty) ? "Medium" : difficulty;
        config.CustomPath = customPath ?? "";
        config.ValidationSplit = 0.2f;
        config.SpiralClasses = ResolveClassCount(dataset, network);
        config.Loss = NetworkOutputWidth(network) == 1 ? "BinaryCrossEntropy" : "CategoricalCrossEntropy";
        return config;
    }

    private static UiRunConfig Clone(UiRunConfig source) => new()
    {
        Dataset = source.Dataset,
        SpiralSamples = source.SpiralSamples,
        SpiralClasses = source.SpiralClasses,
        SpiralSeed = source.SpiralSeed,
        Difficulty = source.Difficulty,
        CustomPath = source.CustomPath,
        ValidationSplit = source.ValidationSplit,
        BatchSize = source.BatchSize,
        Epochs = source.Epochs,
        LearningRate = source.LearningRate,
        EarlyStop = source.EarlyStop,
        EarlyStopPatience = source.EarlyStopPatience,
        EarlyStopMinDelta = source.EarlyStopMinDelta,
        Optimizer = source.Optimizer,
        Loss = source.Loss,
        AdamBeta1 = source.AdamBeta1,
        AdamBeta2 = source.AdamBeta2,
        GradientClip = source.GradientClip,
        UseBatchArena = source.UseBatchArena,
        Regularization = source.Regularization,
        RegularizationLambda = source.RegularizationLambda,
        Scheduler = source.Scheduler,
        SchedulerDecayRate = source.SchedulerDecayRate,
        SchedulerDecaySteps = source.SchedulerDecaySteps,
        EnableCheckpointing = source.EnableCheckpointing,
        CheckpointDirectory = source.CheckpointDirectory,
        CheckpointInterval = source.CheckpointInterval,
        Layers = source.Layers.Select(l => NetworkLayoutService.CopyLayerRow(l)).ToList()
    };
}
