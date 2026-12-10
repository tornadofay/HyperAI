using System.Text;
using HyperAI_WPF.Models;

namespace HyperAI_WPF.Services;

public static class RunReportBuilder
{
    public static string BuildSuggestions(UiRunConfig ui, RunResult result, float lastTrainLoss, float bestValLoss, int bestValEpoch, int completedEpochs)
    {
        var tips = new List<string>();
        float val = result.ValidationLoss;
        float train = lastTrainLoss;
        float gap = train > 0 ? (val - train) / Math.Max(train, 1e-6f) : 0f;

        if (result.EarlyStopped)
            tips.Add($"Early stopping triggered at epoch {completedEpochs}. If underfitting, increase patience/min-delta or train longer.");

        if (val > 0.3f && result.Accuracy < 0.80f)
            tips.Add("High loss / low accuracy: try a bigger network (more neurons/layers), lower learning rate (0.001-0.005), or more epochs.");

        if (val >= 0 && val < 0.02f && result.Accuracy > 0.98f)
            tips.Add("Looks very good. If this is unexpected, the dataset may be too easy (try harder difficulty).");

        if (gap > 0.35f && val > train)
            tips.Add("Validation loss is much higher than training loss (possible overfitting). Try a smaller network, more data, or add Dropout.");

        if (gap < -0.10f)
            tips.Add("Training loss is higher than validation loss (can happen with dropout/noise). Check if Dropout is too strong.");

        if (ui.LearningRate >= 0.02f && val > 0.05f)
            tips.Add("Learning rate may be high. Try 0.01 or 0.001 for smoother convergence.");

        if (ui.Optimizer == "SGD" && val > 0.05f)
            tips.Add("SGD can be slower here. Try Adam for faster convergence.");

        if (ui.Dataset is "Circles" or "Moons" or "Spiral" && ui.Layers.Count(l => l.Type == "Dense") < 3)
            tips.Add("This dataset is non-linear; 3+ Dense layers usually learn better.");

        if (ui.Dataset == "Gaussian Blobs" && val < 0.02f)
            tips.Add("Blobs are often easy. Increase difficulty or classes to make it more challenging.");

        if (bestValEpoch > 0 && completedEpochs - bestValEpoch > 20 && !result.EarlyStopped)
            tips.Add("Validation stopped improving long ago. Enable early stopping or reduce epochs.");

        if (tips.Count == 0)
            tips.Add("No obvious issues. Try changing LR, width/depth, or difficulty to compare.");

        return "Suggestions:" + Environment.NewLine + string.Join(Environment.NewLine, tips.Select(t => "- " + t));
    }

    public static string BuildConfusionMatrix(List<ScatterPoint> points)
    {
        if (points.Count == 0) return "No prediction data.";
        int maxClass = 0;
        foreach (var p in points) { if (p.Label > maxClass) maxClass = p.Label; if (p.Predicted > maxClass) maxClass = p.Predicted; }
        int size = maxClass + 1;
        var counts = new int[size, size];
        foreach (var p in points)
        {
            if (p.Label >= 0 && p.Label < size && p.Predicted >= 0 && p.Predicted < size)
                counts[p.Label, p.Predicted]++;
        }
        var sb = new StringBuilder();
        sb.AppendLine("Confusion matrix (rows=actual, cols=predicted):");
        sb.Append("actual\\pred".PadRight(14));
        for (int c = 0; c < size; c++) sb.Append($"P{c}".PadLeft(8));
        sb.AppendLine();
        for (int r = 0; r < size; r++)
        {
            sb.Append($"A{r}".PadRight(14));
            for (int c = 0; c < size; c++) sb.Append(counts[r, c].ToString().PadLeft(8));
            sb.AppendLine();
        }
        return sb.ToString().TrimEnd();
    }

    public static (int correct, int wrong) CountPredictionCorrectness(List<ScatterPoint> points)
    {
        int correct = 0;
        foreach (var p in points) if (p.Predicted == p.Label) correct++;
        return (correct, points.Count - correct);
    }
}
