using HyperAI_WPF.Services;
using ScottPlot;
using ScottPlot.WPF;

namespace HyperAI_WPF.Charts;

/// <summary>
/// Renders the Test tab's local charts: actual classes, predicted classes,
/// a confusion matrix, and per-class accuracy.
/// </summary>
public static class TestChartRenderer
{
    public static void Render(
        WpfPlot? actualPlot,
        WpfPlot? predictedPlot,
        WpfPlot? confusionPlot,
        WpfPlot? perClassPlot,
        NetworkEvaluationResult result)
    {
        ChartRenderer.DrawScatter(
            actualPlot,
            "Actual classes",
            result.Predictions.Select(p => (p.X, p.Y, p.Label)).ToList(),
            showLegend: true,
            smallLegend: true);

        ChartRenderer.DrawScatter(
            predictedPlot,
            "Predicted classes",
            result.Predictions.Select(p => (p.X, p.Y, p.Predicted)).ToList(),
            showLegend: true,
            smallLegend: true);

        DrawConfusionMatrix(confusionPlot, result.Confusion);
        DrawPerClassAccuracy(perClassPlot, result.PerClassAccuracy);
    }

    public static void DrawConfusionMatrix(WpfPlot? plot, int[,]? confusion)
    {
        if (plot == null) return;
        plot.Plot.Clear();
        plot.Plot.Title("Confusion matrix (rows actual, columns predicted)");

        int classCount = confusion?.GetLength(0) ?? 0;
        if (confusion == null || classCount == 0)
        {
            plot.Plot.HideLegend();
            plot.Refresh();
            return;
        }

        var values = new double[classCount, classCount];
        for (int actual = 0; actual < classCount; actual++)
            for (int predicted = 0; predicted < classCount; predicted++)
                values[actual, predicted] = confusion[actual, predicted];

        plot.Plot.Add.Heatmap(values);

        var labelBackground = Color.FromHex("#FFFFFF").WithAlpha(200);
        for (int actual = 0; actual < classCount; actual++)
        {
            for (int predicted = 0; predicted < classCount; predicted++)
            {
                var text = plot.Plot.Add.Text(
                    confusion[actual, predicted].ToString(),
                    predicted + 0.5,
                    classCount - actual - 0.5);
                text.LabelAlignment = Alignment.MiddleCenter;
                text.LabelFontSize = 11;
                text.LabelFontColor = Color.FromHex("#1B1B1B");
                text.LabelBackgroundColor = labelBackground;
            }
        }

        plot.Plot.Axes.AutoScale();
        plot.Refresh();
    }

    public static void DrawPerClassAccuracy(WpfPlot? plot, float[]? perClassAccuracy)
    {
        if (plot == null) return;
        plot.Plot.Clear();
        plot.Plot.Title("Per-class accuracy");

        if (perClassAccuracy == null || perClassAccuracy.Length == 0)
        {
            plot.Plot.HideLegend();
            plot.Refresh();
            return;
        }

        var positions = Enumerable.Range(0, perClassAccuracy.Length).Select(i => (double)i).ToArray();
        var values = perClassAccuracy.Select(a => (double)a).ToArray();
        var bars = plot.Plot.Add.Bars(positions, values);
        bars.LegendText = "Accuracy";
        for (int i = 0; i < bars.Bars.Count; i++)
            bars.Bars[i].FillColor = ChartRenderer.ClassColor(i);

        for (int i = 0; i < values.Length; i++)
        {
            var text = plot.Plot.Add.Text(
                perClassAccuracy[i].ToString("P0"),
                positions[i],
                Math.Min(1.06, values[i] + 0.04));
            text.LabelAlignment = Alignment.LowerCenter;
            text.LabelFontSize = 10;
            text.LabelFontColor = Color.FromHex("#1B1B1B");
        }

        plot.Plot.Axes.SetLimitsY(0, 1.1);
        plot.Plot.Axes.AutoScaleX();
        plot.Plot.HideLegend();
        plot.Refresh();
    }
}
