using System.IO;
using System.Text.Json;
using HyperAI_WPF.Models;

namespace HyperAI_WPF.Services;

public static class RunConfigStore
{
    private static readonly JsonSerializerOptions SerializerOptions = new() { WriteIndented = true };

    public static void Save(UiRunConfig config, string path)
    {
        var json = JsonSerializer.Serialize(config, SerializerOptions);
        File.WriteAllText(path, json);
    }

    public static UiRunConfig Load(string path)
    {
        var json = File.ReadAllText(path);
        var config = JsonSerializer.Deserialize<UiRunConfig>(json);
        if (config == null) throw new InvalidOperationException("Config file was empty or invalid.");
        return config;
    }
}
