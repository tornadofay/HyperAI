using System.Collections.ObjectModel;
using HyperAI_WPF.Logging;
using HyperAI_WPF.Models;
using Microsoft.Extensions.Logging;

namespace HyperAI_WPF.ViewModels;

public sealed class LogsViewModel
{
    public const int MaxPerFlush = 250;
    public const int TraceCapacity = 2000;
    public const int DebugCapacity = 2000;
    public const int InformationCapacity = 3000;
    public const int ErrorCapacity = 3000;

    public UiLogSink Sink { get; } = new();

    public string MinLogLevel { get; set; } = "Information";
    public bool ShowInfo { get; set; } = true;
    public bool ShowDebug { get; set; }
    public bool ShowTrace { get; set; }
    public bool ShowWarnErr { get; set; } = true;
    public string Filter { get; set; } = string.Empty;
    public bool AutoScroll { get; set; } = true;

    public ObservableCollection<LogRow> InfoLogs { get; } = [];
    public ObservableCollection<LogRow> DebugLogs { get; } = [];
    public ObservableCollection<LogRow> TraceLogs { get; } = [];
    public ObservableCollection<LogRow> ErrorLogs { get; } = [];
    public ObservableCollection<LogRow> VisibleLogs { get; } = [];

    public bool FlushLogs(LogFilterOptions options, out bool scrollToBottom, int maxPerFlush = MaxPerFlush)
    {
        scrollToBottom = false;
        int processed = 0;

        while (processed < maxPerFlush && Sink.TryDequeue(out var entry) && entry != null)
        {
            processed++;
            var row = new LogRow
            {
                Time = entry.Timestamp.ToString("HH:mm:ss.fff"),
                Level = entry.Level.ToString(),
                Category = entry.Category,
                Scopes = entry.Scopes,
                Message = entry.Message
            };

            switch (entry.Level)
            {
                case LogLevel.Trace:
                    AppendLog(TraceLogs, row, TraceCapacity);
                    break;
                case LogLevel.Debug:
                    AppendLog(DebugLogs, row, DebugCapacity);
                    break;
                case LogLevel.Information:
                    AppendLog(InfoLogs, row, InformationCapacity);
                    break;
                default:
                    AppendLog(ErrorLogs, row, ErrorCapacity);
                    break;
            }
        }

        if (processed == 0) return false;

        scrollToBottom = RefreshVisibleLogs(options);
        return true;
    }

    public bool RefreshVisibleLogs(LogFilterOptions options)
    {
        VisibleLogs.Clear();
        var filter = options.Filter?.Trim() ?? string.Empty;

        void AddRange(ObservableCollection<LogRow> source, bool show)
        {
            if (!show) return;
            foreach (var row in source)
            {
                if (MatchesFilter(row, filter)) VisibleLogs.Add(row);
            }
        }

        AddRange(ErrorLogs, options.ShowWarnErr);
        AddRange(InfoLogs, options.ShowInfo);
        AddRange(DebugLogs, options.ShowDebug);
        AddRange(TraceLogs, options.ShowTrace);

        var sorted = VisibleLogs.OrderBy(r => r.Time).ToList();
        VisibleLogs.Clear();
        foreach (var row in sorted) VisibleLogs.Add(row);

        return options.AutoScroll && VisibleLogs.Count > 0;
    }

    public static bool MatchesFilter(LogRow row, string? filter)
    {
        var trimmed = filter?.Trim() ?? string.Empty;
        if (trimmed.Length == 0) return true;

        return (row.Message?.Contains(trimmed, StringComparison.OrdinalIgnoreCase) ?? false)
            || (row.Category?.Contains(trimmed, StringComparison.OrdinalIgnoreCase) ?? false)
            || (row.Level?.Contains(trimmed, StringComparison.OrdinalIgnoreCase) ?? false);
    }

    public static void AppendLog(ObservableCollection<LogRow> target, LogRow row, int maxRows)
    {
        target.Add(row);
        while (target.Count > maxRows)
            target.RemoveAt(0);
    }

    public LogFilterOptions CaptureFilterOptions() => new(
        ShowInfo: ShowInfo,
        ShowDebug: ShowDebug,
        ShowTrace: ShowTrace,
        ShowWarnErr: ShowWarnErr,
        Filter: Filter,
        AutoScroll: AutoScroll);

    public void ClearLogs()
    {
        Sink.Clear();
        InfoLogs.Clear();
        DebugLogs.Clear();
        TraceLogs.Clear();
        ErrorLogs.Clear();
        VisibleLogs.Clear();
    }

    public void ClearLogBuffers() => ClearLogs();
}

public sealed record LogFilterOptions(
    bool ShowInfo,
    bool ShowDebug,
    bool ShowTrace,
    bool ShowWarnErr,
    string? Filter,
    bool AutoScroll)
{
    public static LogFilterOptions Defaults { get; } = new(ShowInfo: true, ShowDebug: false, ShowTrace: false, ShowWarnErr: true, Filter: "", AutoScroll: true);
}
