using ScottPlot;

namespace HyperAI_WPF.Charts;

public static class ChartRenderer
{
    public static void DrawLine(ScottPlot.WPF.WpfPlot? plot, string title, IReadOnlyList<(double x, double y)>? points, string colorHex, bool visible, double? referenceY = null, string referenceLabel = "")
    {
        if (plot == null) return;
        plot.Plot.Clear();
        plot.Plot.Title(title);
        points ??= Array.Empty<(double x, double y)>();
        if (referenceY.HasValue)
        {
            var h = plot.Plot.Add.HorizontalLine(referenceY.Value);
            h.Color = ScottPlot.Color.FromHex("#888888");
            h.LinePattern = LinePattern.Dotted;
            if (!string.IsNullOrWhiteSpace(referenceLabel)) h.LegendText = referenceLabel;
        }
        if (visible && points.Count > 0)
        {
            var xs = points.Select(p => p.x).ToArray();
            var ys = points.Select(p => p.y).ToArray();
            var s = plot.Plot.Add.Scatter(xs, ys);
            s.Color = ScottPlot.Color.FromHex(colorHex);
            s.MarkerSize = 3;
            s.LineWidth = 1.5f;
        }
        plot.Plot.Axes.AutoScale();
        plot.Refresh();
    }

    public static void DrawScatter(ScottPlot.WPF.WpfPlot? plot, string title, IReadOnlyList<(double x, double y, int label)>? points)
    {
        if (plot == null) return;
        plot.Plot.Clear();
        plot.Plot.Title(title);
        points ??= Array.Empty<(double x, double y, int label)>();
        if (points.Count == 0)
        {
            plot.Refresh();
            return;
        }

        // group by label
        var groups = points.GroupBy(p => p.label).OrderBy(g => g.Key);
        foreach (var g in groups)
        {
            var xs = g.Select(p => p.x).ToArray();
            var ys = g.Select(p => p.y).ToArray();
            var sc = plot.Plot.Add.ScatterPoints(xs, ys);
            sc.Color = PaletteColor(g.Key);
            sc.MarkerSize = 5;
            sc.LegendText = $"Class {g.Key}";
        }
        plot.Plot.ShowLegend(Alignment.UpperRight);
        plot.Plot.Axes.AutoScale();
        plot.Refresh();
    }

    private static ScottPlot.Color PaletteColor(int label)
    {
        string[] palette = { "#1E90FF", "#FF4500", "#3CB371", "#DAA520", "#9370DB", "#008080", "#FF69B4", "#8B4513" };
        int idx = ((label % palette.Length) + palette.Length) % palette.Length;
        return ScottPlot.Color.FromHex(palette[idx]);
    }

    public static List<(double x, double y)> BuildMovingAverage(IReadOnlyList<(double x, double y)> points, int window)
    {
        var result = new List<(double x, double y)>();
        if (points.Count == 0) return result;
        window = Math.Max(2, window);
        double sum = 0;
        for (int i = 0; i < points.Count; i++)
        {
            sum += points[i].y;
            if (i >= window) sum -= points[i - window].y;
            int count = Math.Min(i + 1, window);
            result.Add((points[i].x, sum / count));
        }
        return result;
    }

    public static List<(double x, double y)> BuildDelta(IReadOnlyList<(double x, double y)> points)
    {
        var result = new List<(double x, double y)>();
        if (points.Count < 2) return result;
        for (int i = 1; i < points.Count; i++)
            result.Add((points[i].x, points[i].y - points[i - 1].y));
        return result;
    }
}
