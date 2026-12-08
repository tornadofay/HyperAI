using Microsoft.Extensions.Logging;
using System.Collections.Concurrent;

namespace HyperAI_UI.Logging
{
    public sealed class UiLogEntry
    {
        public DateTime Timestamp { get; init; } = DateTime.Now;
        public LogLevel Level { get; init; }
        public string Category { get; init; } = "";
        public string Message { get; init; } = "";
        public string Scopes { get; init; } = "";
        public string Formatted { get; init; } = "";
    }

    public sealed class UiLogSink
    {
        private readonly ConcurrentQueue<UiLogEntry> _queue = new();
        public event Action? EntryAdded;

        public void Add(UiLogEntry entry)
        {
            _queue.Enqueue(entry);
            EntryAdded?.Invoke();
        }

        public bool TryDequeue(out UiLogEntry? entry) => _queue.TryDequeue(out entry);

        public void Clear()
        {
            while (_queue.TryDequeue(out _)) { }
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

        public UiLogger(UiLogSink sink, string category, IExternalScopeProvider scopeProvider)
        {
            _sink = sink;
            _category = category;
            _scopeProvider = scopeProvider;
        }

        public IDisposable BeginScope<TState>(TState state) where TState : notnull => _scopeProvider.Push(state);

        public bool IsEnabled(LogLevel logLevel) => logLevel != LogLevel.None;

        public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
        {
            if (!IsEnabled(logLevel)) return;

            var scopes = new List<string>();
            _scopeProvider.ForEachScope<object?>((scope, _) =>
            {
                if (scope != null) scopes.Add(scope.ToString() ?? "");
            }, null);

            var msg = formatter(state, exception);
            if (exception != null) msg += Environment.NewLine + exception;

            var scopeText = scopes.Count > 0 ? $"[Scope: {string.Join(", ", scopes)}] " : "";
            var formatted = $"{scopeText}[{DateTime.Now:yyyy-MM-dd HH:mm:ss.fff}] [{logLevel}] {_category}: {msg}";

            _sink.Add(new UiLogEntry
            {
                Timestamp = DateTime.Now,
                Level = logLevel,
                Category = _category,
                Message = msg,
                Scopes = scopes.Count > 0 ? string.Join(", ", scopes) : "",
                Formatted = formatted
            });
        }
    }
}
