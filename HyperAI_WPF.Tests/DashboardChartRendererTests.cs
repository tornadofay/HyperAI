using System.Runtime.ExceptionServices;
using HyperAI_WPF.Charts;
using HyperAI_WPF.Models;
using HyperAI_WPF.ViewModels;
using ScottPlot.WPF;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class DashboardChartRendererTests
{
    [TestMethod]
    public void RenderPredictionPoints_BuildsRenderedPointsAndDrawsPredictionPlot()
    {
        RunOnSta(() =>
        {
            var plot = new WpfPlot();
            var progress = new ProgressViewModel();
            progress.SetLastPredictionDetails(
            [
                new ScatterPoint(0, 0, Label: 0, Predicted: 0),
                new ScatterPoint(1, 1, Label: 0, Predicted: 1),
                new ScatterPoint(2, 2, Label: 1, Predicted: 1)
            ]);

            DashboardChartRenderer.RenderPredictionPoints(plot, progress, showCorrectness: true);

            CollectionAssert.AreEqual(new[] { 2, 1, 2 }, progress.PredictionPoints.Select(p => p.label).ToList());
        });
    }

    [TestMethod]
    public void DrawPredictionChart_EmptyAndNonempty_DoNotThrow()
    {
        RunOnSta(() =>
        {
            var plot = new WpfPlot();
            var progress = new ProgressViewModel();

            DashboardChartRenderer.DrawPredictionChart(plot, progress);
            Assert.AreEqual(0, progress.PredictionPoints.Count);

            progress.PredictionPoints.Add((0, 0, 1));
            DashboardChartRenderer.DrawPredictionChart(plot, progress);
            Assert.AreEqual(1, progress.PredictionPoints.Count);
        });
    }

    [TestMethod]
    public void DrawChart_RendersAllChartsFromProgressViewModel()
    {
        RunOnSta(() =>
        {
            var validation = new WpfPlot();
            var batch = new WpfPlot();
            var smoothed = new WpfPlot();
            var delta = new WpfPlot();
            var predictions = new WpfPlot();
            var progress = new ProgressViewModel();

            progress.ValidationLossPoints.Add((1, 0.5));
            progress.ValidationLossPoints.Add((2, 0.25));
            progress.BatchLossPoints.Add((1, 0.5));
            progress.BatchLossPoints.Add((2, 0.4));
            progress.PredictionPoints.Add((0, 0, 1));

            DashboardChartRenderer.DrawChart(validation, batch, smoothed, delta, predictions, progress);
        });
    }

    [TestMethod]
    public void DrawChart_NullPlots_AreNoOp()
    {
        var progress = new ProgressViewModel();
        progress.ValidationLossPoints.Add((1, 1));
        progress.BatchLossPoints.Add((1, 1));

        DashboardChartRenderer.DrawChart(null, null, null, null, null, progress);
        DashboardChartRenderer.DrawPredictionChart(null, progress);
    }

    private static void RunOnSta(Action action)
    {
        Exception? error = null;
        var thread = new Thread(() =>
        {
            try { action(); }
            catch (Exception ex) { error = ex; }
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        thread.Join();

        if (error != null) ExceptionDispatchInfo.Capture(error).Throw();
    }
}
