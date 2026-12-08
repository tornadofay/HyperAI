using Microsoft.Extensions.Logging;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Reflection.Metadata;
using System.Text;
using System.Threading.Tasks;

namespace HyperAI.Loggings
{
    //public class ConsoleLoggerProvider : ILoggerProvider
    //    where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    //{
    //    public LogLevel CurrentLogLevel { get; set; } = LogLevel.Info;

    //    private readonly StringBuilder logBuilder = new StringBuilder();

    //    public void Log(string message, LogLevel level = LogLevel.Info)
    //    {
    //        var logMessage = $"[{level}] [{typeof(T).Name} Logger] {message}";
    //        Console.WriteLine(logMessage);
    //        logBuilder.AppendLine(logMessage);
    //    }

    //    public string GetLogs()
    //    {
    //        return logBuilder.ToString();
    //    }
    //}
}
