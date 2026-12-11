using HyperAI_WPF.Models;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class ProgressViewModelTests
{
    [TestMethod]
    public void ApplyProgress_EpochCompleted_UpdatesProgressLossBestSummaryAndRenderedLine()
    {
        var vm = new ProgressViewModel();
        var p = EpochProgress(epoch: 1, totalEpochs: 3, loss: 0.4f, trainLoss: 0.3f, hasValidation: true);

        var update = vm.ApplyProgress(p, new DateTime(2024, 1, 1, 0, 0, 0, DateTimeKind.Utc));

        Assert.AreEqual(3, vm.EpochMaximum);
        Assert.AreEqual(1, vm.EpochValue);
        Assert.AreEqual(10, vm.BatchMaximum);
        Assert.AreEqual(0, vm.BatchValue);
        Assert.AreEqual("Epoch 1/3 Batch 0/10 Loss=0.400000", update.StatusText);
        Assert.IsTrue(update.IsEpochCompleted);
        Assert.IsTrue(update.ShouldDraw);
        Assert.IsFalse(update.SnapshotAdded);
        Assert.AreEqual(1, vm.ValidationLossPoints.Count);
        Assert.AreEqual(1.0, vm.ValidationLossPoints[0].x);
        Assert.AreEqual(0.4f, vm.ValidationLossPoints[0].y, 1e-9);
        Assert.AreEqual(0.3f, vm.LastTrainLoss);
        Assert.AreEqual(0.4f, vm.LastValLoss);
        Assert.AreEqual(0.4f, vm.BestValLoss);
        Assert.AreEqual(1, vm.BestValEpoch);
        Assert.AreEqual(
            "Run summary: Epoch 1/3 | Best val: 0.400000 (ep 1) | Last train: 0.300000 | Last val: 0.400000",
            update.RunSummary);
        Assert.IsNotNull(update.RenderedProgressLines);
        StringAssert.Contains(update.RenderedProgressLines, "Epoch 1/3 - Train: 0.300000");
        StringAssert.Contains(update.RenderedProgressLines, "Val: 0.400000");
    }

    [TestMethod]
    public void BuildEpochProgressLine_UsesOriginalFormattingAndNoValidationText()
    {
        var p = EpochProgress(epoch: 2, totalEpochs: 5, loss: 0.25f, trainLoss: 0.5f, hasValidation: false) with
        {
            LearningRate = 0.01234f,
            EpochSeconds = 1.234f
        };

        var line = ProgressViewModel.BuildEpochProgressLine(p);

        Assert.AreEqual("Epoch 2/5 - Train: 0.500000 | Val: n/a | LR: 0.01234 | 1.23s", line);
    }

    [TestMethod]
    public void ApplyProgress_EpochWithoutValidation_DoesNotChangeValidationMetrics()
    {
        var vm = new ProgressViewModel();
        vm.ApplyProgress(EpochProgress(1, 1, 0.1f, 0.2f, hasValidation: true));
        var bestBefore = vm.BestValLoss;
        var lastBefore = vm.LastValLoss;

        var update = vm.ApplyProgress(EpochProgress(2, 1, 0.05f, 0.1f, hasValidation: false));

        Assert.AreEqual(bestBefore, vm.BestValLoss);
        Assert.AreEqual(lastBefore, vm.LastValLoss);
        Assert.AreEqual(1, vm.ValidationLossPoints.Count);
        Assert.AreEqual(0.1f, vm.LastTrainLoss);
        StringAssert.Contains(update.RenderedProgressLines, "Val: n/a");
    }

    [TestMethod]
    public void ApplyProgress_TracksBestValidationSeparatelyFromLastValidation()
    {
        var vm = new ProgressViewModel();

        vm.ApplyProgress(EpochProgress(1, 3, 0.3f, 0.4f, hasValidation: true));
        vm.ApplyProgress(EpochProgress(2, 3, 0.2f, 0.4f, hasValidation: true));
        vm.ApplyProgress(EpochProgress(3, 3, 0.25f, 0.4f, hasValidation: true));

        Assert.AreEqual(0.2f, vm.BestValLoss);
        Assert.AreEqual(2, vm.BestValEpoch);
        Assert.AreEqual(0.25f, vm.LastValLoss);
        Assert.AreEqual(3, vm.ValidationLossPoints.Count);
    }

    [TestMethod]
    public void ApplyProgress_BatchAccumulatesWithOriginalGlobalBatchStep()
    {
        var vm = new ProgressViewModel();

        vm.ApplyProgress(BatchProgress(epoch: 1, batch: 1, totalBatches: 3, loss: 0.5f));
        Assert.AreEqual(1, vm.BatchValue);
        vm.ApplyProgress(BatchProgress(epoch: 1, batch: 2, totalBatches: 3, loss: 0.4f));
        Assert.AreEqual(2, vm.BatchValue);
        var nextEpoch = vm.ApplyProgress(new ProgressInfo(Epoch: 2, TotalEpochs: 3, Batch: 1, TotalBatches: 3, Loss: 0.3f));
        Assert.AreEqual(1, vm.BatchValue); // Batch progress resets per epoch in input; x accumulates globally.

        Assert.AreEqual(3, vm.BatchStep);
        Assert.AreEqual(3, vm.BatchLossPoints.Count);
        Assert.AreEqual(1.0, vm.BatchLossPoints[0].x);
        Assert.AreEqual(0.5f, vm.BatchLossPoints[0].y, 1e-9);
        Assert.AreEqual(2.0, vm.BatchLossPoints[1].x);
        Assert.AreEqual(0.4f, vm.BatchLossPoints[1].y, 1e-9);
        Assert.AreEqual(3.0, vm.BatchLossPoints[2].x);
        Assert.AreEqual(0.3f, vm.BatchLossPoints[2].y, 1e-9);
        Assert.AreEqual("Epoch 2/3 Batch 1/3", nextEpoch.StatusText.Substring(0, "Epoch 2/3 Batch 1/3".Length));
    }

    [TestMethod]
    public void ApplyProgress_BatchTrimsOldestPointsAtTwoThousand()
    {
        var vm = new ProgressViewModel();

        for (int i = 1; i <= ProgressViewModel.MaxBatchPoints + 5; i++)
            vm.ApplyProgress(BatchProgress(epoch: 1, batch: 1, totalBatches: 1, loss: i));

        Assert.AreEqual(ProgressViewModel.MaxBatchPoints, vm.BatchLossPoints.Count);
        Assert.AreEqual(6.0, vm.BatchLossPoints[0].x);
        Assert.AreEqual(ProgressViewModel.MaxBatchPoints + 5.0, vm.BatchLossPoints[^1].x);
        Assert.AreEqual(ProgressViewModel.MaxBatchPoints + 5, vm.BatchStep);
    }

    [TestMethod]
    public void ApplyProgress_BatchChartDrawing_UsesOneHundredMillisecondsThrottle()
    {
        var vm = new ProgressViewModel();
        var t0 = new DateTime(2024, 1, 1, 0, 0, 0, DateTimeKind.Utc);

        var first = vm.ApplyProgress(BatchProgress(1, 1, 1, 0.1f), t0);
        var tooSoon = vm.ApplyProgress(BatchProgress(1, 1, 1, 0.1f), t0.AddMilliseconds(50));
        var ready = vm.ApplyProgress(BatchProgress(1, 1, 1, 0.1f), t0.AddMilliseconds(100));

        Assert.IsTrue(first.ShouldDraw); // LastChartDrawUtc starts at DateTime.MinValue.
        Assert.IsFalse(tooSoon.ShouldDraw);
        Assert.IsTrue(ready.ShouldDraw);
    }

    [TestMethod]
    public void ApplyProgress_EpochAlwaysDrawsAndUpdatesChartDrawTime()
    {
        var vm = new ProgressViewModel();
        var t0 = new DateTime(2024, 1, 1, 0, 0, 0, DateTimeKind.Utc);
        vm.ApplyProgress(BatchProgress(1, 1, 1, 0.1f), t0);

        var epoch = vm.ApplyProgress(EpochProgress(1, 1, 0.1f, 0.1f, hasValidation: true), t0.AddMilliseconds(1));

        Assert.IsTrue(epoch.ShouldDraw);
    }

    [TestMethod]
    public void ApplyProgress_SnapshotAdded_ReportsSnapshotIndexAndCount()
    {
        var vm = new ProgressViewModel();
        vm.PredictionSnapshots.Add(new PredictionSnapshot(1, []));

        var snapshot = new PredictionSnapshot(2, [new ScatterPoint(1, 2, 0, 1)]);
        var p = EpochProgress(2, 3, 0.2f, 0.3f, hasValidation: true) with { Snapshot = snapshot };

        var update = vm.ApplyProgress(p);

        Assert.IsTrue(update.SnapshotAdded);
        Assert.AreEqual(1, update.SnapshotIndex);
        Assert.AreEqual(2, update.SnapshotCount);
        Assert.AreEqual(2, vm.PredictionSnapshots.Count);
    }

    [TestMethod]
    public void AppendProgressLine_QueuesRecentLinesAndReturnsOriginalRenderCadence()
    {
        var vm = new ProgressViewModel();

        var rendered = new List<bool>();
        for (int i = 1; i <= 6; i++)
            rendered.Add(vm.AppendProgressLine($"line {i}") != null);

        CollectionAssert.AreEqual(new[] { true, true, true, true, true, false }, rendered);
        // i=1..4 true because <=5; i=5 true because %5==0; i=6 false.
    }

    [TestMethod]
    public void AppendProgressLine_KeepsOnlyLastOneThousandLines()
    {
        var vm = new ProgressViewModel();

        for (int i = 1; i <= ProgressViewModel.MaxProgressLines + 10; i++)
            vm.AppendProgressLine($"line {i}");

        Assert.AreEqual(ProgressViewModel.MaxProgressLines, vm.ProgressLines.Count);
        Assert.AreEqual("line 11", vm.ProgressLines.Peek());
        Assert.AreEqual($"line {ProgressViewModel.MaxProgressLines + 10}", vm.ProgressLines.Last());
    }

    [TestMethod]
    public void BuildPredictionPoints_MapsPredictedClassOrCorrectWrong()
    {
        var points = new List<ScatterPoint>
        {
            new(0, 0, Label: 0, Predicted: 1),
            new(1, 1, Label: 1, Predicted: 1),
            new(2, 2, Label: 1, Predicted: 0)
        };

        var normal = ProgressViewModel.BuildPredictionPoints(points, showCorrectness: false);
        var correctness = ProgressViewModel.BuildPredictionPoints(points, showCorrectness: true);

        CollectionAssert.AreEqual(new[] { 1, 1, 0 }, normal.Select(p => p.label).ToList());
        CollectionAssert.AreEqual(new[] { 1, 2, 1 }, correctness.Select(p => p.label).ToList());
        Assert.AreEqual((0.0, 0.0, 1), normal[0]);
    }

    [TestMethod]
    public void ShowCorrectness_RaisesPropertyChanged()
    {
        var vm = new ProgressViewModel();
        string? changed = null;
        vm.PropertyChanged += (_, e) => changed = e.PropertyName;

        vm.ShowCorrectness = true;

        Assert.IsTrue(vm.ShowCorrectness);
        Assert.AreEqual(nameof(ProgressViewModel.ShowCorrectness), changed);
    }

    [TestMethod]
    public void RenderPredictionPoints_FillsRenderedPointsFromLastDetails()
    {
        var vm = new ProgressViewModel();
        vm.SetLastPredictionDetails(
        [
            new ScatterPoint(0, 0, Label: 0, Predicted: 1),
            new ScatterPoint(1, 1, Label: 1, Predicted: 1)
        ]);

        vm.RenderPredictionPoints(showCorrectness: true);

        CollectionAssert.AreEqual(new[] { 1, 2 }, vm.PredictionPoints.Select(p => p.label).ToList());
    }

    [TestMethod]
    public void SelectPredictionSnapshot_ClampsIndexAndRestoresPoints()
    {
        var vm = new ProgressViewModel();
        var first = new PredictionSnapshot(1, [new ScatterPoint(0, 0, 0, 0)]);
        var second = new PredictionSnapshot(2, [new ScatterPoint(1, 1, 1, 1), new ScatterPoint(2, 2, 1, 0)]);
        vm.PredictionSnapshots.Add(first);
        vm.PredictionSnapshots.Add(second);

        Assert.IsTrue(vm.SelectPredictionSnapshot(-5, out int firstIndex));
        Assert.AreEqual(0, firstIndex);
        Assert.AreEqual(1, vm.LastPredictionDetails.Count);

        Assert.IsTrue(vm.SelectPredictionSnapshot(99, out int lastIndex));
        Assert.AreEqual(1, lastIndex);
        Assert.AreEqual(2, vm.LastPredictionDetails.Count);
        Assert.AreEqual(second.Points[1], vm.LastPredictionDetails[1]);
    }

    [TestMethod]
    public void SnapshotIndex_ChangeSelectsSnapshotAndUpdatesInfo()
    {
        var vm = new ProgressViewModel();
        vm.PredictionSnapshots.Add(new PredictionSnapshot(1, [new ScatterPoint(0, 0, 0, 0)]));
        vm.PredictionSnapshots.Add(new PredictionSnapshot(2, [new ScatterPoint(1, 1, 1, 1), new ScatterPoint(2, 2, 1, 0)]));
        vm.SetSnapshotState(max: 1, index: 0, info: "1/2");

        vm.SnapshotIndex = 1;

        Assert.AreEqual(2, vm.LastPredictionDetails.Count);
        Assert.AreEqual("2/2", vm.SnapshotInfo);
        Assert.AreEqual(1, vm.SnapshotIndex);
    }

    [TestMethod]
    public void SelectPredictionSnapshot_NoSnapshots_ReturnsFalse()
    {
        var vm = new ProgressViewModel();

        Assert.IsFalse(vm.SelectPredictionSnapshot(0, out _));
    }

    [TestMethod]
    public void SetLastPredictionDetails_ReplacesExistingDetails()
    {
        var vm = new ProgressViewModel();
        vm.SetLastPredictionDetails([new ScatterPoint(0, 0, 0, 0), new ScatterPoint(1, 1, 1, 1)]);

        vm.SetLastPredictionDetails([new ScatterPoint(2, 2, 0, 1)]);

        Assert.AreEqual(1, vm.LastPredictionDetails.Count);
        Assert.AreEqual(2.0, vm.LastPredictionDetails[0].X);
    }

    [TestMethod]
    public void ClearChartData_ClearsChartStateButNotRunMetrics()
    {
        var vm = new ProgressViewModel();
        vm.ValidationLossPoints.Add((1, 1));
        vm.BatchLossPoints.Add((1, 1));
        vm.PredictionPoints.Add((1, 1, 1));
        vm.PredictionSnapshots.Add(new PredictionSnapshot(1, []));
        vm.SetLastPredictionDetails([new ScatterPoint(0, 0, 0, 0)]);
        vm.ApplyProgress(EpochProgress(1, 1, 0.1f, 0.2f, hasValidation: true));
        var bestBefore = vm.BestValLoss;
        var bestEpochBefore = vm.BestValEpoch;
        var lastTrainBefore = vm.LastTrainLoss;
        var lastValBefore = vm.LastValLoss;

        vm.ClearChartData();

        Assert.AreEqual(0, vm.ValidationLossPoints.Count);
        Assert.AreEqual(0, vm.BatchLossPoints.Count);
        Assert.AreEqual(0, vm.PredictionPoints.Count);
        Assert.AreEqual(0, vm.PredictionSnapshots.Count);
        Assert.AreEqual(0, vm.LastPredictionDetails.Count);
        Assert.AreEqual(0, vm.BatchStep);
        Assert.AreEqual(bestBefore, vm.BestValLoss);
        Assert.AreEqual(bestEpochBefore, vm.BestValEpoch);
        Assert.AreEqual(lastTrainBefore, vm.LastTrainLoss);
        Assert.AreEqual(lastValBefore, vm.LastValLoss);
    }

    [TestMethod]
    public void ResetRunMetrics_ResetsBestAndLastMetrics()
    {
        var vm = new ProgressViewModel();
        vm.ApplyProgress(EpochProgress(1, 1, 0.1f, 0.2f, hasValidation: true));

        vm.ResetRunMetrics();

        Assert.AreEqual(float.PositiveInfinity, vm.BestValLoss);
        Assert.AreEqual(0, vm.BestValEpoch);
        Assert.AreEqual(0, vm.LastTrainLoss);
        Assert.AreEqual(0, vm.LastValLoss);
    }

    [TestMethod]
    public void ResetForRun_ClearsChartAndMetrics()
    {
        var vm = new ProgressViewModel();
        vm.ValidationLossPoints.Add((1, 1));
        vm.BatchLossPoints.Add((1, 1));
        vm.PredictionPoints.Add((1, 1, 1));
        vm.PredictionSnapshots.Add(new PredictionSnapshot(1, []));
        vm.SetLastPredictionDetails([new ScatterPoint(0, 0, 0, 0)]);
        vm.ApplyProgress(BatchProgress(1, 1, 1, 1));
        vm.ApplyProgress(EpochProgress(1, 1, 1, 1, hasValidation: true));

        vm.ResetForRun();

        Assert.AreEqual(0, vm.ValidationLossPoints.Count);
        Assert.AreEqual(0, vm.BatchLossPoints.Count);
        Assert.AreEqual(0, vm.PredictionPoints.Count);
        Assert.AreEqual(0, vm.PredictionSnapshots.Count);
        Assert.AreEqual(0, vm.LastPredictionDetails.Count);
        Assert.AreEqual(0, vm.BatchStep);
        Assert.AreEqual(float.PositiveInfinity, vm.BestValLoss);
        Assert.AreEqual(0, vm.BestValEpoch);
        Assert.AreEqual(0, vm.LastTrainLoss);
        Assert.AreEqual(0, vm.LastValLoss);
    }

    [TestMethod]
    public void ClearProgressLines_ClearsProgressTextQueue()
    {
        var vm = new ProgressViewModel();
        vm.AppendProgressLine("hello");

        vm.ClearProgressLines();

        Assert.AreEqual(0, vm.ProgressLines.Count);
    }

    private static ProgressInfo EpochProgress(int epoch, int totalEpochs, float loss, float trainLoss, bool hasValidation)
        => new(epoch, totalEpochs, Batch: -1, TotalBatches: 10, Loss: loss, TrainLoss: trainLoss, LearningRate: 0.01f, EpochSeconds: 1.0, HasValidation: hasValidation, Snapshot: null);

    private static ProgressInfo BatchProgress(int epoch, int batch, int totalBatches, float loss)
        => new(epoch, TotalEpochs: epoch, Batch: batch, TotalBatches: totalBatches, Loss: loss);
}
