using System.IO;
using HyperAI.Core.NeuralNetworks;
using HyperAI_WPF.Models;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace HyperAI_WPF.Services;

public sealed record NetworkEvaluationResult(
    string DatasetName,
    float Loss,
    float Accuracy,
    int TotalSamples,
    int Correct,
    List<ScatterPoint> Predictions,
    string Summary,
    int ClassCount,
    int[,] Confusion,
    int[] ClassCounts,
    float[] PerClassAccuracy);

/// <summary>
/// Loads the current network's saved weights and evaluates them on a selected dataset.
/// The network architecture and weights stay untouched; only the test dataset changes.
/// </summary>
public static class NetworkEvaluationService
{
    public static async Task<NetworkEvaluationResult> EvaluateAsync(
        UiRunConfig networkConfig,
        string networkFile,
        string? dataset = null,
        int? samples = null,
        int? seed = null,
        string? difficulty = null,
        string? customPath = null,
        CancellationToken cancellationToken = default)
    {
        if (!File.Exists(networkFile))
            throw new FileNotFoundException("Saved network weights were not found.", networkFile);

        string testDataset = string.IsNullOrWhiteSpace(dataset) ? networkConfig.Dataset : dataset;
        if (TestDatasetCatalog.Validate(testDataset, networkConfig) is { } issue)
            throw new InvalidOperationException(issue);

        var testConfig = TestDatasetCatalog.CreateTestConfig(
            networkConfig,
            testDataset,
            samples ?? networkConfig.SpiralSamples,
            seed ?? networkConfig.SpiralSeed,
            difficulty ?? networkConfig.Difficulty,
            customPath ?? networkConfig.CustomPath);

        using var provider = new ServiceCollection()
            .AddLogging(builder => builder.SetMinimumLevel(LogLevel.Warning))
            .BuildServiceProvider();
        var loggerFactory = provider.GetRequiredService<ILoggerFactory>();

        var data = DatasetFactory.Build(testConfig);
        int outputWidth = TestDatasetCatalog.NetworkOutputWidth(networkConfig);
        int datasetClasses = data.TrainLabels.Shape[1] == 1 ? 2 : data.TrainLabels.Shape[1];
        if (outputWidth == 1 && datasetClasses != 2)
            throw new InvalidOperationException(
                $"{testDataset} has {datasetClasses} classes, but the current network has a single binary output.");
        if (outputWidth > 1 && datasetClasses != outputWidth)
            throw new InvalidOperationException(
                $"{testDataset} has {datasetClasses} classes, but the current network outputs {outputWidth} classes.");

        using var network = NetworkBuilderService.Build(loggerFactory, testConfig);
        await network.LoadAsync(networkFile, cancellationToken);

        var testData = ConcatRows(data.TrainData, data.ValData);
        var testLabels = ConcatRows(data.TrainLabels, data.ValLabels);
        var predictions = await network.ForwardAsync(testData);

        var lossLabels = AlignLabels(testLabels, predictions.Shape[1]);
        var loss = NetworkBuilderService.BuildLoss(testConfig).ComputeLoss(predictions, lossLabels);
        float accuracy = PredictionMetrics.ComputeAccuracy(predictions, testLabels);
        int total = predictions.Shape[0];
        int correct = (int)Math.Round(accuracy * total);

        int classCount = outputWidth == 1 ? 2 : outputWidth;
        var (confusion, classCounts, perClass) = PredictionMetrics.BuildConfusion(predictions, testLabels, classCount);
        var points = PredictionMetrics.BuildScatterPoints(testData, testLabels, predictions);
        var summary =
            $"Dataset: {data.Name}{Environment.NewLine}" +
            (string.IsNullOrWhiteSpace(data.Details) ? "" : $"{data.Details}{Environment.NewLine}") +
            $"Weights: {Path.GetFileName(networkFile)}{Environment.NewLine}" +
            $"Test samples: {total}{Environment.NewLine}" +
            $"Test loss: {loss:F6}{Environment.NewLine}" +
            $"Accuracy: {accuracy:P2} ({correct}/{total})";

        return new NetworkEvaluationResult(
            data.Name, loss, accuracy, total, correct, points, summary,
            classCount, confusion, classCounts, perClass);
    }

    private static Tensor<float> ConcatRows(Tensor<float> first, Tensor<float> second)
    {
        if (ReferenceEquals(first, second)) return first;
        if (first.Rank != 2 || second.Rank != 2 || first.Shape[1] != second.Shape[1])
            throw new InvalidOperationException("The Test tab needs matching 2D dataset rows.");

        var result = new Tensor<float>(new[] { first.Shape[0] + second.Shape[0], first.Shape[1] });
        for (int i = 0; i < first.Shape[0]; i++)
            for (int j = 0; j < first.Shape[1]; j++)
                result[i, j] = first[i, j];
        for (int i = 0; i < second.Shape[0]; i++)
            for (int j = 0; j < second.Shape[1]; j++)
                result[first.Shape[0] + i, j] = second[i, j];
        return result;
    }

    /// <summary>Convert labels to the width the network output expects so the loss can be computed.</summary>
    private static Tensor<float> AlignLabels(Tensor<float> labels, int outputWidth)
    {
        if (outputWidth == 1 && labels.Shape[1] > 1)
        {
            var binary = new Tensor<float>(new[] { labels.Shape[0], 1 });
            for (int i = 0; i < labels.Shape[0]; i++)
                binary[i, 0] = PredictionMetrics.LabelAt(labels, i);
            return binary;
        }

        if (outputWidth > 1 && labels.Shape[1] == 1)
        {
            var oneHot = new Tensor<float>(new[] { labels.Shape[0], outputWidth });
            for (int i = 0; i < labels.Shape[0]; i++)
            {
                int label = PredictionMetrics.LabelAt(labels, i);
                if (label >= 0 && label < outputWidth) oneHot[i, label] = 1f;
            }
            return oneHot;
        }

        return labels;
    }
}
