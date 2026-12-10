using HyperAI_WPF.ViewModels;
using ScottPlot.WPF;

namespace HyperAI_WPF.Charts;

public static class DashboardChartRenderer
{
    public static void RenderPredictionPoints(WpfPlot? predictionPlot, ProgressViewModel progress, bool showCorrectness)
    {
        progress.RenderPredictionPoints(showCorrectness);
        DrawPredictionChart(predictionPlot, progress);
    }

    public static void DrawPredictionChart(WpfPlot? predictionPlot, ProgressViewModel progress)
    {
        if (progress.PredictionPoints.Count == 0)
        {
            ChartRenderer.DrawScatter(predictionPlot, "", new List<(double x, double y, int label)>(), showLegend: false);
            return;
        }
        ChartRenderer.DrawScatter(predictionPlot, "", progress.PredictionPoints, showLegend: false);
    }

    public static void DrawChart(
        WpfPlot? validationPlot,
        WpfPlot? batchPlot,
        WpfPlot? smoothedPlot,
        WpfPlot? deltaPlot,
        WpfPlot? predictionPlot,
        ProgressViewModel progress)
    {
        ChartRenderer.DrawLine(validationPlot, "", progress.ValidationLossPoints, "#1E90FF", true, 0.0, "");
        ChartRenderer.DrawLine(batchPlot, "", progress.BatchLossPoints, "#FF4500", true, 0.0, "");

        var smoothed = ChartRenderer.BuildMovingAverage(progress.BatchLossPoints, 10);
        ChartRenderer.DrawLine(smoothedPlot, "", smoothed, "#3CB371", true, 0.0, "");

        var delta = ChartRenderer.BuildDelta(progress.ValidationLossPoints);
        ChartRenderer.DrawLine(deltaPlot, "", delta, "#9370DB", true, 0.0, "");
        DrawPredictionChart(predictionPlot, progress);
    }
}
