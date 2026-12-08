using Microsoft.Extensions.Logging;
using System.Collections.Concurrent;

namespace HyperAI_WPF.Logging;

public sealed class UiLogEntry
{
    public DateTime Timestamp { get; init; }
    public LogLevel Level { get; init; }
    public string Category { get; init; } = "";
    public string Message { get; init; } = "";
    public string Scopes { get; init; } = "";
    public string Formatted { get; init; } = "";
}

public sealed class UiLogSink
{
    private readonly ConcurrentQueue<UiLogEntry> _queue = new();
    private int _count;
    private readonly int _maxEntries;

    public UiLogSink(int maxEntries = 5000)
    {
        _maxEntries = Math.Max(100, maxEntries);
    }

    public void Add(UiLogEntry entry)
    {
        _queue.Enqueue(entry);
        var count = Interlocked.Increment(ref _count);
        while (count > _maxEntries && _queue.TryDequeue(out _))
        {
            count = Interlocked.Decrement(ref _count);
        }
    }

    public bool TryDequeue(out UiLogEntry? entry)
    {
        var ok = _queue.TryDequeue(out entry);
        if (ok) Interlocked.Decrement(ref _count);
        return ok;
    }

    public void Clear()
    {
        while (_queue.TryDequeue(out _)) { }
        Interlocked.Exchange(ref _count, 0);
    }
}

public sealed class UiLoggerProvider : ILoggerProvider
{
    private readonly UiLogSink _sink;
    private readonly IExternalScopeProvider _scopeProvider = new LoggerExternalScopeProvider();
    public UiLoggerProvider(UiLogSink sink) => _sink = sink;
    public ILogger CreateLogger(string categoryName) => new UiLogger(_sink, categoryName, _scopeProvider);
    public void Dispose() { }
}

internal sealed class UiLogger : ILogger
{
    private readonly UiLogSink _sink;
    private readonly string _category;
    private readonly IExternalScopeProvider _scopeProvider;
    private static int _debugTraceCounter;
    public UiLogger(UiLogSink sink, string category, IExternalScopeProvider scopeProvider) { _sink = sink; _category = category; _scopeProvider = scopeProvider; }
    public IDisposable BeginScope<TState>(TState state) where TState : notnull => _scopeProvider.Push(state);
    public bool IsEnabled(LogLevel logLevel) => logLevel != LogLevel.None;
    public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
    {
        if (!IsEnabled(logLevel)) return;

        // Backpressure: sample high-volume Debug/Trace logs to protect UI/memory.
        if (logLevel is LogLevel.Debug or LogLevel.Trace)
        {
            int n = Interlocked.Increment(ref _debugTraceCounter);
            if (n % 10 != 0) return;
        }

        string scopes = "";
        _scopeProvider.ForEachScope<object?>((scope, _) =>
        {
            if (scope == null) return;
            scopes = scopes.Length == 0 ? scope.ToString() ?? "" : scopes + ", " + (scope.ToString() ?? "");
        }, null);
        var msg = formatter(state, exception);
        if (exception != null) msg += Environment.NewLine + exception;
        var formatted = (scopes.Length > 0 ? $"[Scope: {scopes}] " : "") + $"[{DateTime.Now:yyyy-MM-dd HH:mm:ss.fff}] [{logLevel}] {_category}: {msg}";
        _sink.Add(new UiLogEntry { Timestamp = DateTime.Now, Level = logLevel, Category = _category, Message = msg, Scopes = scopes, Formatted = formatted });
    }
}
