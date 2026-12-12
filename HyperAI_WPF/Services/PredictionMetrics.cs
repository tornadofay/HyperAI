using HyperAI_WPF.Models;
using HyperMath.src.Core.Tensor;

namespace HyperAI_WPF.Services;

/// <summary>
/// Shared prediction/accuracy helpers used by training snapshots and network evaluation.
/// </summary>
public static class PredictionMetrics
{
    public static int ArgMaxRow(Tensor<float> tensor, int row)
    {
        int best = 0;
        float bestValue = tensor[row, 0];
        for (int j = 1; j < tensor.Shape[1]; j++)
        {
            float value = tensor[row, j];
            if (value > bestValue) { bestValue = value; best = j; }
        }
        return best;
    }

    public static float ComputeAccuracy(Tensor<float> predictions, Tensor<float> labels, bool isBinary)
    {
        if (labels.Shape[0] == 0) return 0;

        int correct = 0;
        for (int i = 0; i < labels.Shape[0]; i++)
        {
            int predicted = isBinary ? (predictions[i, 0] >= 0.5f ? 1 : 0) : ArgMaxRow(predictions, i);
            int actual = isBinary ? (labels[i, 0] >= 0.5f ? 1 : 0) : ArgMaxRow(labels, i);
            if (predicted == actual) correct++;
        }
        return (float)correct / labels.Shape[0];
    }

    /// <summary>
    /// Builds scatter points for 2D feature datasets. Image datasets produce an empty list.
    /// </summary>
    public static List<ScatterPoint> BuildScatterPoints(
        Tensor<float> inputs,
        Tensor<float> labels,
        Tensor<float> predictions,
        bool isBinary,
        int maxPoints = 2000)
    {
        var points = new List<ScatterPoint>();
        if (inputs.Rank != 2) return points;

        int n = inputs.Shape[0];
        if (n == 0) return points;

        int limit = Math.Min(n, Math.Max(1, maxPoints));
        int step = Math.Max(1, n / limit);
        for (int i = 0; i < n; i += step)
        {
            double x = Convert.ToDouble(inputs[i, 0]);
            double y = inputs.Shape[1] > 1 ? Convert.ToDouble(inputs[i, 1]) : 0.0;
            int label = isBinary ? (labels[i, 0] >= 0.5f ? 1 : 0) : ArgMaxRow(labels, i);
            int predicted = isBinary ? (predictions[i, 0] >= 0.5f ? 1 : 0) : ArgMaxRow(predictions, i);
            points.Add(new ScatterPoint(x, y, label, predicted));
        }
        return points;
    }
}
