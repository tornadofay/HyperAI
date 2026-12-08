using Microsoft.Extensions.Logging;
using System.Collections.Concurrent;
using System.Text;

namespace HyperAI.Loggings.StringLogger
{
    public class StringLoggerProvider : ILoggerProvider
    {
        private readonly ConcurrentQueue<string> _logQueue;
        private readonly IExternalScopeProvider? _scopeProvider = new LoggerExternalScopeProvider();

        public StringLoggerProvider(ConcurrentQueue<string> logQueue)
        {
            _logQueue = logQueue;
        }

        public ILogger CreateLogger(string categoryName)
        {
            return new StringLogger(_logQueue, categoryName, _scopeProvider);
        }

        public void Dispose()
        {
            // No resources to dispose
        }
    }

    public class StringLogger : ILogger
    {
        private readonly ConcurrentQueue<string> _logQueue;
        private readonly string _categoryName;
        private readonly IExternalScopeProvider _scopeProvider;


        public StringLogger(ConcurrentQueue<string> logQueue, string categoryName, IExternalScopeProvider scopeProvider)
        {
            _logQueue = logQueue;
            _categoryName = categoryName;
            _scopeProvider = scopeProvider;
        }

        public IDisposable BeginScope<TState>(TState state)
        {
            return _scopeProvider.Push(state);
        }


        public bool IsEnabled(LogLevel logLevel)
        {
            // Only enable logs at or above Information level
            // return logLevel == Microsoft.Extensions.Logging.LogLevel.Debug;
            switch (logLevel)
            {
                case LogLevel.Trace:
                    return true;
                case LogLevel.Debug:
                    return true;
                case LogLevel.Information:
                    return true;
                case LogLevel.Warning:
                    return true;
                case LogLevel.Error:
                    return true;
                case LogLevel.Critical:
                    return true;
                case LogLevel.None:
                    return false;
                default:
                    return false;
            }
            // return true;
        }

        public void Log<TState>(LogLevel logLevel, EventId eventId,
                                TState state, Exception exception, Func<TState, Exception, string> formatter)
        {
            if (!IsEnabled(logLevel))
                return;

            var message = formatter(state, exception);

            // Collect scope information
            var scopes = new List<string>();
            _scopeProvider?.ForEachScope<object>((scope, state) =>
            {
                scopes.Add(scope.ToString());
            }, null);

            // Format the log message
            StringBuilder logs = new StringBuilder();

            if (scopes.Any())
            {
                logs.Append($"[Scope: {string.Join(", ", scopes)}] ");
            }

            
            logs.Append($"[{DateTime.Now:yyyy-MM-dd HH:mm:ss.fff}] [{logLevel}] {_categoryName}: {message}");


            if (exception != null)
            {
                logs.AppendLine();
                logs.AppendLine(exception.ToString());
            }

            _logQueue.Enqueue(logs.ToString());
        }
    }
}
