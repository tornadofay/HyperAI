using HyperAI.Core.NeuralNetworks;
using HyperAI.Core.Trainings.Evaluators;
using HyperAI.Core.Trainings.Trainers;
using HyperAI.LearningRateSchedulers;
using HyperAI_WPF.Logging;
using HyperAI_WPF.Models;
using HyperMath.src.Core.Regularizations;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using System.IO;
using System.Text;

namespace HyperAI_WPF.Services;

public sealed class TrainingRunner
{
    public async Task<RunResult> RunAsync(UiRunConfig ui, UiLogSink sink, IProgress<ProgressInfo> progress, CancellationToken ct, LogLevel minLogLevel = LogLevel.Information)
    {
        using var sp = BuildServiceProvider(sink, minLogLevel);
        var loggerFactory = sp.GetRequiredService<ILoggerFactory>();
        var data = DatasetFactory.Build(ui);

        using var network = NetworkBuilderService.Build(loggerFactory, ui);
        var loss = NetworkBuilderService.BuildLoss(ui);
        var opt = NetworkBuilderService.BuildOptimizer(ui);

        bool resumedFromWeights = false;
        if (!string.IsNullOrWhiteSpace(ui.InitialNetworkFile) && File.Exists(ui.InitialNetworkFile))
        {
            await network.LoadAsync(ui.InitialNetworkFile, ct);
            resumedFromWeights = true;
        }

        IRegularization<float>? regularization = ui.Regularization switch
        {
            "L1" => new L1Regularization<float>(ui.RegularizationLambda > 0 ? ui.RegularizationLambda : 0.0001f),
            "L2" => new L2Regularization<float>(ui.RegularizationLambda > 0 ? ui.RegularizationLambda : 0.0001f),
            _ => null
        };
        ILearningRateScheduler<float>? scheduler = ui.Scheduler switch
        {
            "ExponentialDecay" => new ExponentialDecayScheduler<float>(ui.LearningRate, ui.SchedulerDecayRate > 0 ? ui.SchedulerDecayRate : 0.95f, Math.Max(1, ui.SchedulerDecaySteps)),
            _ => null
        };

        var trainer = new Trainer<float>(network, loss, opt,
            loggerFactory.CreateLogger<Trainer<float>>(), ui.Epochs, ui.BatchSize, regularization, scheduler,
            loggerFactory.CreateLogger<Evaluator<float>>());
        trainer.UseEarlyStopping = ui.EarlyStop;
        trainer.EarlyStoppingPatience = Math.Max(1, ui.EarlyStopPatience);
        trainer.EarlyStoppingMinDelta = Math.Max(0f, ui.EarlyStopMinDelta);
        trainer.GradientClippingThreshold = ui.GradientClip > 0 ? ui.GradientClip : 1.0f;
        trainer.UseBatchArena = ui.UseBatchArena;
        trainer.EnableCheckpointing = ui.EnableCheckpointing;
        trainer.CheckpointDirectory = string.IsNullOrWhiteSpace(ui.CheckpointDirectory) ? "checkpoints" : ui.CheckpointDirectory;
        trainer.CheckpointInterval = Math.Max(1, ui.CheckpointInterval);
        trainer.SkipWeightInitialization = resumedFromWeights;

        int totalBatches = (data.TrainData.Shape[0] + ui.BatchSize - 1) / ui.BatchSize;
        int completedEpochs = 0;
        var snapshots = new System.Collections.Generic.List<PredictionSnapshot>();
        trainer.BatchCompleted += (e, b, l) =>
        {
            if (b == 1 || b == totalBatches || b % 5 == 0)
                progress.Report(new ProgressInfo(e, trainer.Epochs, b, totalBatches, l));
        };
        trainer.EpochCompleted += (e, _, _) => completedEpochs = e;
        trainer.EpochMetricsAvailable += (m) =>
        {
            PredictionSnapshot? snap = null;
            if (true) // every epoch for live prediction updates
            {
                try
                {
                    var pred = network.ForwardAsync(data.ValData).GetAwaiter().GetResult();
                    var pts = new System.Collections.Generic.List<ScatterPoint>();
                    int n = data.ValData.Shape[0];
                    int maxPoints = Math.Min(n, 1000);
                    int step = Math.Max(1, n / maxPoints);
                    for (int i = 0; i < n; i += step)
                    {
                        double x = Convert.ToDouble(data.ValData[i, 0]);
                        double y = data.ValData.Shape[1] > 1 ? Convert.ToDouble(data.ValData[i, 1]) : 0.0;
                        int label = data.IsBinaryXor ? (data.ValLabels[i, 0] >= 0.5f ? 1 : 0) : ArgMaxRow(data.ValLabels, i);
                        int p = data.IsBinaryXor ? (pred[i, 0] >= 0.5f ? 1 : 0) : ArgMaxRow(pred, i);
                        pts.Add(new ScatterPoint(x, y, label, p));
                    }
                    snap = new PredictionSnapshot(m.Epoch, pts);
                    snapshots.Add(snap);
                }
                catch { /* snapshot is optional */ }
            }
            progress.Report(new ProgressInfo(m.Epoch, m.TotalEpochs, -1, totalBatches, m.ValidationLoss, m.TrainLoss, m.LearningRate, m.EpochSeconds, m.HasValidation, m.SamplesPerSecond, m.BestValidationLoss, snap));
        };

        await trainer.TrainAsync(data.TrainData, data.TrainLabels, data.ValData, data.ValLabels, ct);

        await SaveWeightsAsync(network, ui.SaveNetworkFile);

        var predictions = await network.ForwardAsync(data.ValData);
        float valLoss = loss.ComputeLoss(predictions, data.ValLabels);
        float acc = data.IsBinaryXor ? ComputeBinaryAccuracy(predictions, data.ValLabels) : ComputeClassAccuracy(predictions, data.ValLabels);

        var sb = new StringBuilder();
        sb.AppendLine($"Dataset: {data.Name}");
        if (!string.IsNullOrWhiteSpace(data.Details)) sb.AppendLine(data.Details);
        sb.AppendLine($"Train: {data.TrainData.Shape[0]} samples, Validation: {data.ValData.Shape[0]} samples");
        string featureDesc = data.TrainData.Rank == 2 ? data.TrainData.Shape[1].ToString() : string.Join("x", data.TrainData.Shape.Skip(1));
        sb.AppendLine($"Input shape: [{featureDesc}], Labels: {data.TrainLabels.Shape[1]}");
        if (trainer.EarlyStopTriggered)
            sb.AppendLine($"Early stopping: triggered (patience {trainer.EarlyStoppingPatience}, best val loss {trainer.BestValidationLoss:F6})");
        sb.AppendLine();
        if (data.IsBinaryXor && data.ValData.Rank == 2)
        {
            sb.AppendLine("Predictions:");
            for (int i = 0; i < predictions.Shape[0]; i++)
                sb.AppendLine($"Input: {data.ValData[i, 0]:0}, {data.ValData[i, 1]:0} => Predicted={predictions[i, 0]:F4} Target={data.ValLabels[i, 0]:0}");
            sb.AppendLine();
        }
        else if (data.ValData.Rank != 2)
        {
            sb.AppendLine("Predictions: (image dataset - scatter preview unavailable)");
            sb.AppendLine();
        }
        sb.AppendLine(network.GetNetworkSummary());

        var points = new System.Collections.Generic.List<ScatterPoint>();
        if (data.ValData.Rank == 2)
        {
            int n = data.ValData.Shape[0];
            int maxPoints = Math.Min(n, 2000);
            int step = Math.Max(1, n / maxPoints);
            for (int i = 0; i < n; i += step)
            {
                double x = Convert.ToDouble(data.ValData[i, 0]);
                double y = data.ValData.Shape[1] > 1 ? Convert.ToDouble(data.ValData[i, 1]) : 0.0;
                int label = data.IsBinaryXor ? (data.ValLabels[i, 0] >= 0.5f ? 1 : 0) : ArgMaxRow(data.ValLabels, i);
                int pred = data.IsBinaryXor ? (predictions[i, 0] >= 0.5f ? 1 : 0) : ArgMaxRow(predictions, i);
                points.Add(new ScatterPoint(x, y, label, pred));
            }
        }

        return new RunResult(valLoss, acc, sb.ToString(), points, trainer.EarlyStopTriggered, completedEpochs, snapshots);
    }

    private static async Task SaveWeightsAsync(NeuralNetwork<float> network, string? path)
    {
        if (string.IsNullOrWhiteSpace(path)) return;

        try
        {
            var directory = Path.GetDirectoryName(path);
            if (!string.IsNullOrWhiteSpace(directory)) Directory.CreateDirectory(directory);
            await network.SaveAsync(path, CancellationToken.None);
        }
        catch
        {
            // Weight persistence is best-effort; completion reports still apply.
        }
    }

    private static ServiceProvider BuildServiceProvider(UiLogSink sink, LogLevel minLogLevel)
    {
        var services = new ServiceCollection();
        services.AddLogging(builder =>
        {
            builder.SetMinimumLevel(minLogLevel);
            builder.AddProvider(new UiLoggerProvider(sink));
        });
        return services.BuildServiceProvider();
    }

    private static float ComputeBinaryAccuracy(Tensor<float> preds, Tensor<float> target)
    {
        int correct = 0;
        for (int i = 0; i < preds.Shape[0]; i++)
        {
            int pred = preds[i, 0] >= 0.5f ? 1 : 0;
            int actual = target[i, 0] >= 0.5f ? 1 : 0;
            if (pred == actual) correct++;
        }
        return preds.Shape[0] == 0 ? 0 : (float)correct / preds.Shape[0];
    }

    private static float ComputeClassAccuracy(Tensor<float> predictions, Tensor<float> labels)
    {
        int correct = 0;
        for (int i = 0; i < labels.Shape[0]; i++)
            if (ArgMaxRow(predictions, i) == ArgMaxRow(labels, i)) correct++;
        return labels.Shape[0] == 0 ? 0 : (float)correct / labels.Shape[0];
    }

    private static int ArgMaxRow(Tensor<float> t, int row)
    {
        int best = 0; float bestV = t[row, 0];
        for (int j = 1; j < t.Shape[1]; j++) { float v = t[row, j]; if (v > bestV) { bestV = v; best = j; } }
        return best;
    }
}

