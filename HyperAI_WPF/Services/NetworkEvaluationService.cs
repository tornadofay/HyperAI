using System.IO;
using HyperAI.Core.NeuralNetworks;
using HyperAI_WPF.Models;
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
    string Summary);

/// <summary>
/// Loads saved weights into a network built from the current run config and
/// evaluates them on the configured dataset, without touching training state.
/// </summary>
public static class NetworkEvaluationService
{
    public static async Task<NetworkEvaluationResult> EvaluateAsync(
        UiRunConfig config,
        string networkFile,
        CancellationToken cancellationToken = default)
    {
        if (!File.Exists(networkFile))
            throw new FileNotFoundException("Saved network weights were not found.", networkFile);

        using var provider = new ServiceCollection()
            .AddLogging(builder => builder.SetMinimumLevel(LogLevel.Warning))
            .BuildServiceProvider();
        var loggerFactory = provider.GetRequiredService<ILoggerFactory>();

        var data = DatasetFactory.Build(config);
        using var network = NetworkBuilderService.Build(loggerFactory, config);
        await network.LoadAsync(networkFile, cancellationToken);

        var predictions = await network.ForwardAsync(data.ValData);
        var loss = NetworkBuilderService.BuildLoss(config).ComputeLoss(predictions, data.ValLabels);
        float accuracy = PredictionMetrics.ComputeAccuracy(predictions, data.ValLabels, data.IsBinaryXor);
        int total = predictions.Shape[0];
        int correct = (int)Math.Round(accuracy * total);

        var points = PredictionMetrics.BuildScatterPoints(data.ValData, data.ValLabels, predictions, data.IsBinaryXor);
        var summary =
            $"Dataset: {data.Name}{Environment.NewLine}" +
            (string.IsNullOrWhiteSpace(data.Details) ? "" : $"{data.Details}{Environment.NewLine}") +
            $"Weights: {Path.GetFileName(networkFile)}{Environment.NewLine}" +
            $"Validation samples: {total}{Environment.NewLine}" +
            $"Validation loss: {loss:F6}{Environment.NewLine}" +
            $"Accuracy: {accuracy:P2} ({correct}/{total})";

        return new NetworkEvaluationResult(data.Name, loss, accuracy, total, correct, points, summary);
    }
}
