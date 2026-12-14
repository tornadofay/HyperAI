using HyperAI_WPF.Models;

namespace HyperAI_WPF.Services;

public static class RunConfigValidator
{
    public static List<string> Validate(UiRunConfig ui)
    {
        var issues = new List<string>();
        if (ui.Layers.Count == 0) { issues.Add("Add at least one layer."); return issues; }

        var planned = ui.Layers.Where(l => l.Type.Contains("(planned)", StringComparison.OrdinalIgnoreCase)).Select(l => l.Type).Distinct().ToList();
        if (planned.Count > 0) issues.Add($"Planned layer(s) not implemented yet: {string.Join(", ", planned)}. Remove them or replace with Dense/BatchNorm/Dropout.");

        bool isImageDataset = ui.Dataset.Contains("8x8", StringComparison.OrdinalIgnoreCase) && ui.Dataset.Contains("Conv2D", StringComparison.OrdinalIgnoreCase);
        int drawnClasses = Math.Max(2, ui.Dataset == DrawnDatasetStore.DatasetName ? DrawnDatasetStore.GetClassCount() : 0);
        int expectedInput = ui.Dataset switch { "XOR" or "Noisy XOR" or "Spiral" or "Circles" or "Moons" or "Gaussian Blobs" or "Concentric Rings" or "Checkerboard" or "Pinwheel" or DrawnDatasetStore.DatasetName => 2, _ => ui.Layers[0].InputSize };
        int expectedOutput = ui.Dataset switch
        {
            "XOR" or "Noisy XOR" => 1,
            DrawnDatasetStore.DatasetName => drawnClasses == 2 ? 1 : drawnClasses,
            "Spiral" or "Gaussian Blobs" or "Concentric Rings" or "Pinwheel" => Math.Max(2, ui.SpiralClasses),
            "Circles" or "Moons" or "Checkerboard" or "Tiny Stripes (8x8, Conv2D)" or "Tiny Squares (8x8, Conv2D)" => 2,
            _ => ui.Layers[^1].OutputSize
        };

        if (!isImageDataset && ui.Layers[0].Type == "Dense" && ui.Layers[0].InputSize != expectedInput)
            issues.Add($"First Dense layer input should be {expectedInput} for {ui.Dataset}.");
        if (isImageDataset && ui.Layers[0].Type != "Conv2D")
            issues.Add("Image datasets should start with a Conv2D layer (NCHW input).");

        for (int i = 0; i < ui.Layers.Count; i++)
        {
            var l = ui.Layers[i];
            if (l.Type == "Dense")
            {
                if (l.InputSize <= 0) issues.Add($"Layer {i + 1} (Dense): input size must be > 0.");
                if (l.OutputSize <= 0) issues.Add($"Layer {i + 1} (Dense): output size must be > 0.");
            }
            if (l.Type == "Conv2D")
            {
                if (l.InputSize <= 0) issues.Add($"Layer {i + 1} (Conv2D): in channels must be > 0.");
                if (l.OutputSize <= 0) issues.Add($"Layer {i + 1} (Conv2D): out channels must be > 0.");
                if (l.KernelSize <= 0) issues.Add($"Layer {i + 1} (Conv2D): kernel size must be > 0.");
            }
        }

        for (int i = 1; i < ui.Layers.Count; i++)
        {
            var prev = ui.Layers[i - 1];
            var cur = ui.Layers[i];
            if (cur.Type == "Dense" && prev.Type == "Dense" && prev.OutputSize != cur.InputSize)
                issues.Add($"Layer {i + 1}: input {cur.InputSize} does not match previous output {prev.OutputSize}.");
            if (cur.Type == "Dense" && (prev.Type == "Conv2D" || prev.Type == "Flatten") && cur.InputSize <= 0)
                issues.Add($"Layer {i + 1} (Dense): input size must be set manually after Conv2D/Flatten (flattened feature count).");
        }

        var last = ui.Layers[^1];
        if (last.Type == "Dense" && last.OutputSize != expectedOutput)
            issues.Add($"Last Dense layer output should be {expectedOutput} for {ui.Dataset}.");

        if (ui.BatchSize <= 0) issues.Add("Batch size must be > 0.");
        if (ui.Epochs <= 0) issues.Add("Epochs must be > 0.");
        if (ui.LearningRate <= 0) issues.Add("Learning rate must be > 0.");
        if (ui.GradientClip < 0) issues.Add("Gradient clip must be >= 0 (0 disables clipping).");
        if (ui.EarlyStop && ui.EarlyStopPatience <= 0) issues.Add("Early stop patience must be > 0.");
        if (ui.EarlyStop && ui.EarlyStopMinDelta < 0) issues.Add("Early stop min delta must be >= 0.");
        if (ui.Optimizer == "Adam")
        {
            if (ui.AdamBeta1 <= 0 || ui.AdamBeta1 >= 1) issues.Add("Adam beta1 should be between 0 and 1.");
            if (ui.AdamBeta2 <= 0 || ui.AdamBeta2 >= 1) issues.Add("Adam beta2 should be between 0 and 1.");
        }
        if (ui.Regularization != "None" && ui.RegularizationLambda < 0) issues.Add("Regularization lambda must be >= 0.");
        if (ui.Scheduler == "ExponentialDecay")
        {
            if (ui.SchedulerDecayRate <= 0) issues.Add("Scheduler decay rate must be > 0.");
            if (ui.SchedulerDecaySteps <= 0) issues.Add("Scheduler decay steps must be > 0.");
        }
        if (ui.Dataset == "Custom (CSV)" && (ui.ValidationSplit <= 0 || ui.ValidationSplit >= 0.9f))
            issues.Add("Custom CSV validation split must be between 0 and 0.9.");
        if (ui.Dataset == DrawnDatasetStore.DatasetName && (ui.ValidationSplit < 0 || ui.ValidationSplit >= 0.9f))
            issues.Add("Custom drawn dataset validation split must be between 0 and 0.9.");
        if (ui.Dataset == DrawnDatasetStore.DatasetName && !DrawnDatasetStore.Exists())
            issues.Add("The drawn dataset is empty. Open Draw Custom Dataset..., draw points of both classes, and save.");
        if (ui.Dataset == DrawnDatasetStore.DatasetName && DrawnDatasetStore.Exists())
        {
            if (drawnClasses == 2 && ui.Loss == "CategoricalCrossEntropy")
                issues.Add("Two-class drawn datasets use BinaryCrossEntropy with a single Sigmoid output.");
            else if (drawnClasses > 2 && ui.Loss == "BinaryCrossEntropy")
                issues.Add($"Drawn datasets with {drawnClasses} classes use CategoricalCrossEntropy with {drawnClasses} outputs.");
        }
        if (ui.EnableCheckpointing)
        {
            if (string.IsNullOrWhiteSpace(ui.CheckpointDirectory)) issues.Add("Checkpoint folder is required when checkpointing is enabled.");
            if (ui.CheckpointInterval <= 0) issues.Add("Checkpoint interval must be > 0.");
        }
        return issues;
    }
}
