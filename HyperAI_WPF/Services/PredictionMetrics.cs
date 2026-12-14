using HyperAI_WPF.Models;
using HyperMath.src.Core.Tensor;

namespace HyperAI_WPF.Services;

/// <summary>
/// Shared prediction/accuracy helpers used by training snapshots and network evaluation.
/// Label tensors are either binary (one 0/1 column) or one-hot rows, and the shape
/// alone is enough to tell which one a tensor is.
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

    /// <summary>Reads a class index from a binary column or a one-hot row.</summary>
    public static int LabelAt(Tensor<float> labels, int row)
    {
        if (labels.Rank != 2 || row < 0 || row >= labels.Shape[0] || labels.Shape[1] == 0) return 0;
        return labels.Shape[1] == 1
            ? (labels[row, 0] >= 0.5f ? 1 : 0)
            : ArgMaxRow(labels, row);
    }

    /// <summary>Reads a predicted class index from a binary column or a score row.</summary>
    public static int PredictedAt(Tensor<float> predictions, int row)
    {
        if (predictions.Rank != 2 || row < 0 || row >= predictions.Shape[0] || predictions.Shape[1] == 0) return 0;
        return predictions.Shape[1] == 1
            ? (predictions[row, 0] >= 0.5f ? 1 : 0)
            : ArgMaxRow(predictions, row);
    }

    public static float ComputeAccuracy(Tensor<float> predictions, Tensor<float> labels)
    {
        int rows = Math.Min(predictions.Shape[0], labels.Shape[0]);
        if (rows == 0) return 0;

        int correct = 0;
        for (int i = 0; i < rows; i++)
        {
            if (PredictedAt(predictions, i) == LabelAt(labels, i)) correct++;
        }
        return (float)correct / rows;
    }

    /// <summary>
    /// Builds scatter points for 2D feature datasets. Image datasets produce an empty list.
    /// </summary>
    public static List<ScatterPoint> BuildScatterPoints(
        Tensor<float> inputs,
        Tensor<float> labels,
        Tensor<float> predictions,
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
            points.Add(new ScatterPoint(x, y, LabelAt(labels, i), PredictedAt(predictions, i)));
        }
        return points;
    }

    /// <summary>
    /// Counts actual-vs-predicted pairs for a confusion matrix and derives per-class accuracy.
    /// </summary>
    public static (int[,] Confusion, int[] ActualCounts, float[] PerClassAccuracy) BuildConfusion(
        Tensor<float> predictions,
        Tensor<float> labels,
        int classCount)
    {
        classCount = Math.Max(2, classCount);
        var confusion = new int[classCount, classCount];
        var actualCounts = new int[classCount];
        int rows = Math.Min(predictions.Shape[0], labels.Shape[0]);
        for (int i = 0; i < rows; i++)
        {
            int actual = Math.Clamp(LabelAt(labels, i), 0, classCount - 1);
            int predicted = Math.Clamp(PredictedAt(predictions, i), 0, classCount - 1);
            actualCounts[actual]++;
            confusion[actual, predicted]++;
        }

        var perClass = new float[classCount];
        for (int i = 0; i < classCount; i++)
            perClass[i] = actualCounts[i] == 0 ? 0f : (float)confusion[i, i] / actualCounts[i];

        return (confusion, actualCounts, perClass);
    }
}
