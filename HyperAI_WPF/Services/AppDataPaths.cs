using System.IO;

namespace HyperAI_WPF.Services;

/// <summary>
/// Resolves the app data folder from the current environment instead of the cached
/// SpecialFolder result, so tests and portable runs can redirect it via LOCALAPPDATA.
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
    public static string RunHistoryFile => Path.Combine(HyperAIDirectory, "run-history.json");
    public static string UiSettingsFile => Path.Combine(HyperAIDirectory, "ui-settings.json");
}
