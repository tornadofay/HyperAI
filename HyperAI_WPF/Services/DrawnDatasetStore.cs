using System.Globalization;
using System.IO;

namespace HyperAI_WPF.Services;

/// <summary>One point drawn on the custom dataset canvas. Labels are class indices (0-based).</summary>
public sealed record DrawnPoint(double X, double Y, int Label);

/// <summary>
/// Persists the mouse-drawn 2D classification dataset as a small CSV file.
/// Supports up to <see cref="MaxClasses"/> classes.
/// </summary>
public static class DrawnDatasetStore
{
    public const string DatasetName = "Custom (Drawn)";
    public const int MaxClasses = 3;
    private const string Header = "x,y,label";

    public static string DefaultFilePath => AppDataPaths.DrawnDatasetFile;

    public static List<DrawnPoint> Load(string? path = null)
    {
        var points = new List<DrawnPoint>();
        try
        {
            var filePath = path ?? DefaultFilePath;
            if (!File.Exists(filePath)) return points;

            foreach (var line in File.ReadLines(filePath))
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                if (line.StartsWith("x,", StringComparison.OrdinalIgnoreCase)) continue;

                var parts = line.Split(',');
                if (parts.Length < 3) continue;
                if (!double.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out var x)) continue;
                if (!double.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out var y)) continue;
                if (!int.TryParse(parts[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out var label)) continue;
                if (!double.IsFinite(x) || !double.IsFinite(y)) continue;

                points.Add(new DrawnPoint(x, y, ClampLabel(label)));
            }
        }
        catch
        {
            // A corrupted drawing must never block startup or dataset selection.
            points.Clear();
        }
        return points;
    }

    public static void Save(IEnumerable<DrawnPoint> points, string? path = null)
    {
        var filePath = path ?? DefaultFilePath;
        var list = points.ToList();
        if (list.Count == 0)
        {
            if (File.Exists(filePath)) File.Delete(filePath);
            return;
        }

        var directory = Path.GetDirectoryName(filePath);
        if (!string.IsNullOrWhiteSpace(directory)) Directory.CreateDirectory(directory);

        using var writer = new StreamWriter(filePath);
        writer.WriteLine(Header);
        foreach (var point in list)
        {
            writer.WriteLine(string.Join(',',
                point.X.ToString("R", CultureInfo.InvariantCulture),
                point.Y.ToString("R", CultureInfo.InvariantCulture),
                ClampLabel(point.Label).ToString(CultureInfo.InvariantCulture)));
        }
    }

    public static void Clear(string? path = null)
    {
        var filePath = path ?? DefaultFilePath;
        if (File.Exists(filePath)) File.Delete(filePath);
    }

    public static bool Exists(string? path = null) => File.Exists(path ?? DefaultFilePath);

    /// <summary>Number of contiguous classes present (highest label + 1). Zero when empty.</summary>
    public static int GetClassCount(IReadOnlyCollection<DrawnPoint> points)
        => points.Count == 0 ? 0 : points.Max(p => ClampLabel(p.Label)) + 1;

    public static int GetClassCount(string? path = null) => GetClassCount(Load(path));

    private static int ClampLabel(int label) => Math.Clamp(label, 0, MaxClasses - 1);
}
