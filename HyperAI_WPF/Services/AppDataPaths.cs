using System.IO;

namespace HyperAI_WPF.Services;

/// <summary>
/// Resolves app paths. Settings live under LOCALAPPDATA; history lives next to the
/// executable so portable builds keep their runs beside the app.
/// </summary>
public static class AppDataPaths
{
    public static string LocalAppData
    {
        get
        {
            var redirected = Environment.GetEnvironmentVariable("LOCALAPPDATA");
            return string.IsNullOrWhiteSpace(redirected)
                ? Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData)
                : redirected;
        }
    }

    public static string HyperAIDirectory => Path.Combine(LocalAppData, "HyperAI");
    public static string UiSettingsFile => Path.Combine(HyperAIDirectory, "ui-settings.json");
    public static string DrawnDatasetFile => Path.Combine(HyperAIDirectory, "drawn-dataset.csv");

    /// <summary>
    /// History lives next to the executable so it travels with portable builds.
    /// Tests can redirect it through HYPERAI_HISTORY_DIR.
    /// </summary>
    public static string HistoryDirectory
    {
        get
        {
            var redirected = Environment.GetEnvironmentVariable("HYPERAI_HISTORY_DIR");
            return string.IsNullOrWhiteSpace(redirected)
                ? Path.Combine(AppContext.BaseDirectory, "history")
                : redirected;
        }
    }

    public static string RunHistoryFile => Path.Combine(HistoryDirectory, "run-history.json");
}
