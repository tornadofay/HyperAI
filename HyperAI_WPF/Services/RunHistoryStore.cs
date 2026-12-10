using System.IO;
using System.Text.Json;
using HyperAI_WPF.Models;

namespace HyperAI_WPF.Services;

public static class RunHistoryStore
{
    private const int MaxRows = 50;

    public static string DefaultFilePath
    {
        get
        {
            var dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "HyperAI");
            return Path.Combine(dir, "run-history.json");
        }
    }

    public static List<RunHistoryRow> Load(string? path = null)
    {
        return TryLoad(path, out var rows) ? rows : [];
    }

    public static bool TryLoad(string? path, out List<RunHistoryRow> rows)
    {
        rows = [];
        try
        {
            var filePath = path ?? DefaultFilePath;
            if (!File.Exists(filePath)) return false;

            var json = File.ReadAllText(filePath);
            var items = JsonSerializer.Deserialize<List<RunHistoryRow>>(json);
            if (items == null) return false;

            rows = items.Take(MaxRows).ToList();
            return true;
        }
        catch
        {
            // Ignore corrupted history; history must never block startup.
            rows = [];
            return false;
        }
    }

    public static void Save(IEnumerable<RunHistoryRow> rows, string? path = null)
    {
        try
        {
            var filePath = path ?? DefaultFilePath;
            var dir = Path.GetDirectoryName(filePath);
            if (!string.IsNullOrWhiteSpace(dir)) Directory.CreateDirectory(dir);

            var json = JsonSerializer.Serialize(rows.ToList(), new JsonSerializerOptions { WriteIndented = true });
            File.WriteAllText(filePath, json);
        }
        catch
        {
            // History persistence is best-effort and must not block UI interactions.
        }
    }
}
