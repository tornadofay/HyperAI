using System.IO;

namespace HyperAI_WPF.Services;

/// <summary>
/// Stores trained network weights beside the run history and resolves the
/// relative paths recorded in <see cref="Models.RunHistoryRow.NetworkFile"/>.
/// </summary>
public static class TrainedNetworkStore
{
    public const string NetworkFolderName = "networks";

    public static string NetworkDirectory(string historyDirectory)
        => Path.Combine(historyDirectory, NetworkFolderName);

    public static string CreateNewPath(string historyDirectory, DateTime? timestamp = null)
    {
        var stamp = timestamp ?? DateTime.Now;
        return Path.Combine(
            NetworkDirectory(historyDirectory),
            $"run-{stamp:yyyyMMdd-HHmmss-fff}-{Guid.NewGuid():N}.json");
    }

    /// <summary>Records a path relative to the history folder so the folder stays portable.</summary>
    public static string? ToStoredPath(string historyDirectory, string? fullPath)
    {
        if (string.IsNullOrWhiteSpace(fullPath) || !File.Exists(fullPath)) return null;

        var fullHistory = Path.GetFullPath(historyDirectory);
        var fullNetwork = Path.GetFullPath(fullPath);
        var relative = Path.GetRelativePath(fullHistory, fullNetwork);
        return relative.StartsWith("..", StringComparison.Ordinal) ? fullNetwork : relative;
    }

    /// <summary>Resolves a stored path back to an absolute file path that exists, or null.</summary>
    public static string? Resolve(string historyDirectory, string? storedPath)
    {
        if (string.IsNullOrWhiteSpace(storedPath)) return null;

        var fullPath = Path.IsPathRooted(storedPath)
            ? storedPath
            : Path.Combine(historyDirectory, storedPath);
        return File.Exists(fullPath) ? Path.GetFullPath(fullPath) : null;
    }
}
