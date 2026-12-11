using HyperAI_WPF.Logging;
using HyperAI_WPF.Models;
using HyperAI_WPF.ViewModels;
using Microsoft.Extensions.Logging;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class LogsViewModelTests
{
    [TestMethod]
    public void CaptureFilterOptions_ReturnsCurrentFiltersAndAutoScroll()
    {
        var vm = new LogsViewModel
        {
            MinLogLevel = "Warning",
            ShowInfo = false,
            ShowDebug = true,
            ShowTrace = true,
            ShowWarnErr = false,
            Filter = "needle",
            AutoScroll = false
        };

        var options = vm.CaptureFilterOptions();

        Assert.IsFalse(options.ShowInfo);
        Assert.IsTrue(options.ShowDebug);
        Assert.IsTrue(options.ShowTrace);
        Assert.IsFalse(options.ShowWarnErr);
        Assert.AreEqual("needle", options.Filter);
        Assert.IsFalse(options.AutoScroll);
    }

    [TestMethod]
    public void LogsViewModel_RaisesPropertyChangedForFilterProperties()
    {
        var vm = new LogsViewModel();
        var changed = new List<string?>();
        vm.PropertyChanged += (_, e) => changed.Add(e.PropertyName);

        vm.ShowWarnErr = false;
        vm.Filter = "needle";
        vm.MinLogLevel = "Debug";
        vm.ShowWarnErr = false; // no duplicate notification

        CollectionAssert.AreEqual(
            new[] { nameof(LogsViewModel.ShowWarnErr), nameof(LogsViewModel.Filter), nameof(LogsViewModel.MinLogLevel) },
            changed);
    }

    [TestMethod]
    public void FlushLogs_RoutesLevelsAndPreservesOriginalFields()
    {
        var vm = new LogsViewModel();
        var timestamp = new DateTime(2024, 1, 2, 12, 34, 56, 789, DateTimeKind.Local);
        vm.Sink.Add(Entry(LogLevel.Trace, "trace message", "TraceCat", "scope-a", timestamp));
        vm.Sink.Add(Entry(LogLevel.Debug, "debug message", "DebugCat", "scope-b", timestamp.AddMilliseconds(1)));
        vm.Sink.Add(Entry(LogLevel.Information, "info message", "InfoCat", "scope-c", timestamp.AddMilliseconds(2)));
        vm.Sink.Add(Entry(LogLevel.Warning, "warn message", "WarnCat", "scope-d", timestamp.AddMilliseconds(3)));
        vm.Sink.Add(Entry(LogLevel.Error, "error message", "ErrorCat", "scope-e", timestamp.AddMilliseconds(4)));
        vm.Sink.Add(Entry(LogLevel.Critical, "critical message", "CriticalCat", "scope-f", timestamp.AddMilliseconds(5)));

        var processed = vm.FlushLogs(LogFilterOptions.Defaults, out _, maxPerFlush: 100);

        Assert.IsTrue(processed);
        Assert.AreEqual(1, vm.TraceLogs.Count);
        Assert.AreEqual(1, vm.DebugLogs.Count);
        Assert.AreEqual(1, vm.InfoLogs.Count);
        Assert.AreEqual(3, vm.ErrorLogs.Count); // Warning + Error + Critical share original Warn/Error bucket.

        var trace = vm.TraceLogs.Single();
        Assert.AreEqual(timestamp.ToString("HH:mm:ss.fff"), trace.Time);
        Assert.AreEqual("Trace", trace.Level);
        Assert.AreEqual("TraceCat", trace.Category);
        Assert.AreEqual("scope-a", trace.Scopes);
        Assert.AreEqual("trace message", trace.Message);
    }

    [TestMethod]
    public void FlushLogs_AppliesMaxPerFlushWithoutDroppingRemainingEntries()
    {
        var vm = new LogsViewModel();
        for (int i = 1; i <= 300; i++) vm.Sink.Add(Entry(LogLevel.Information, $"message {i}"));

        var first = vm.FlushLogs(LogFilterOptions.Defaults, out _, maxPerFlush: LogsViewModel.MaxPerFlush);
        var second = vm.FlushLogs(LogFilterOptions.Defaults, out _, maxPerFlush: LogsViewModel.MaxPerFlush);

        Assert.IsTrue(first);
        Assert.IsTrue(second);
        Assert.AreEqual(300, vm.InfoLogs.Count); // Capacity is 3000; maxPerFlush only limits each drain.
        // 300 total were drained across two calls; verify no entries remain.
        Assert.IsFalse(vm.FlushLogs(LogFilterOptions.Defaults, out _, maxPerFlush: 1));
    }

    [TestMethod]
    public void FlushLogs_EmptySink_ReturnsFalse()
    {
        var vm = new LogsViewModel();

        Assert.IsFalse(vm.FlushLogs(LogFilterOptions.Defaults, out _));
    }

    [TestMethod]
    public void AppendLog_CapsTargetAndRemovesOldestRows()
    {
        var target = new System.Collections.ObjectModel.ObservableCollection<LogRow>();

        for (int i = 1; i <= 5; i++)
            LogsViewModel.AppendLog(target, new LogRow { Message = $"message {i}" }, maxRows: 3);

        CollectionAssert.AreEqual(new[] { "message 3", "message 4", "message 5" }, target.Select(r => r.Message).ToList());
    }

    [TestMethod]
    public void FlushLogs_AppliesOriginalCapacitiesPerLevel()
    {
        var trace = CreateDrained(LogLevel.Trace, LogsViewModel.TraceCapacity + 5);
        var debug = CreateDrained(LogLevel.Debug, LogsViewModel.DebugCapacity + 5);
        var information = CreateDrained(LogLevel.Information, LogsViewModel.InformationCapacity + 5);
        var error = CreateDrained(LogLevel.Warning, LogsViewModel.ErrorCapacity + 5);

        Assert.AreEqual(LogsViewModel.TraceCapacity, trace.TraceLogs.Count);
        Assert.AreEqual(LogsViewModel.DebugCapacity, debug.DebugLogs.Count);
        Assert.AreEqual(LogsViewModel.InformationCapacity, information.InfoLogs.Count);
        Assert.AreEqual(LogsViewModel.ErrorCapacity, error.ErrorLogs.Count);
        Assert.AreEqual("message 6", trace.TraceLogs[0].Message); // First five removed for TraceCapacity+5 total.
    }

    private static LogsViewModel CreateDrained(LogLevel level, int count)
    {
        var vm = new LogsViewModel();
        AddEntries(vm, level, count);
        Drain(vm);
        return vm;
    }

    [TestMethod]
    public void RefreshVisibleLogs_FiltersByLevelAndCaseInsensitiveTrimmedText()
    {
        var vm = new LogsViewModel();
        vm.InfoLogs.Add(Row("12:00:00.000", "Information", "Training", "Loss improved", scopes: "scope-a"));
        vm.InfoLogs.Add(Row("12:00:01.000", "Information", "Dataset", "Loaded", scopes: "scope-b"));
        vm.DebugLogs.Add(Row("12:00:02.000", "Debug", "Training", "Batch detail"));
        vm.TraceLogs.Add(Row("12:00:03.000", "Trace", "Training", "Trace detail"));
        vm.ErrorLogs.Add(Row("12:00:04.000", "Error", "Training", "Failed badly"));

        var options = new LogFilterOptions(ShowInfo: true, ShowDebug: false, ShowTrace: false, ShowWarnErr: false, Filter: "  loss  ", AutoScroll: false);
        vm.RefreshVisibleLogs(options);

        Assert.AreEqual(1, vm.VisibleLogs.Count);
        Assert.AreEqual("Loss improved", vm.VisibleLogs[0].Message);
    }

    [TestMethod]
    public void RefreshVisibleLogs_CanShowLevelsAndMatchMessageCategoryOrLevel()
    {
        var vm = new LogsViewModel();
        vm.InfoLogs.Add(Row("12:00:00.000", "Information", "Training", "hello"));
        vm.DebugLogs.Add(Row("12:00:01.000", "Debug", "Dataset", "world"));
        vm.TraceLogs.Add(Row("12:00:02.000", "Trace", "Chart", "x"));
        vm.ErrorLogs.Add(Row("12:00:03.000", "Error", "Runner", "failed"));

        vm.RefreshVisibleLogs(new LogFilterOptions(true, true, true, true, Filter: "TRAINING", AutoScroll: false));
        Assert.AreEqual(1, vm.VisibleLogs.Count);
        Assert.AreEqual("Information", vm.VisibleLogs[0].Level);

        vm.RefreshVisibleLogs(new LogFilterOptions(true, true, true, true, Filter: "world", AutoScroll: false));
        Assert.AreEqual(1, vm.VisibleLogs.Count);
        Assert.AreEqual("world", vm.VisibleLogs[0].Message);

        vm.RefreshVisibleLogs(new LogFilterOptions(true, true, true, true, Filter: "trace", AutoScroll: false));
        Assert.IsTrue(vm.VisibleLogs.Any(r => r.Level == "Trace"));
    }

    [TestMethod]
    public void RefreshVisibleLogs_DoesNotMatchScopesInActualLogView()
    {
        var vm = new LogsViewModel();
        vm.InfoLogs.Add(Row("12:00:00.000", "Information", "Training", "hello", scopes: "needle"));

        vm.RefreshVisibleLogs(new LogFilterOptions(true, true, true, true, Filter: "needle", AutoScroll: false));

        Assert.AreEqual(0, vm.VisibleLogs.Count);
    }

    [TestMethod]
    public void RefreshVisibleLogs_SortsByOriginalTimeStringAndReturnsAutoScrollOnlyWhenRowsExist()
    {
        var vm = new LogsViewModel();
        vm.InfoLogs.Add(Row("12:00:02.000", "Information", "A", "second"));
        vm.InfoLogs.Add(Row("12:00:00.000", "Information", "A", "first"));
        vm.InfoLogs.Add(Row("12:00:01.000", "Information", "A", "middle"));

        var scroll = vm.RefreshVisibleLogs(new LogFilterOptions(true, false, false, false, Filter: "", AutoScroll: true));

        CollectionAssert.AreEqual(new[] { "first", "middle", "second" }, vm.VisibleLogs.Select(r => r.Message).ToList());
        Assert.IsTrue(scroll);

        var noRows = vm.RefreshVisibleLogs(new LogFilterOptions(true, false, false, false, Filter: "not found", AutoScroll: true));
        Assert.IsFalse(noRows);
    }

    [TestMethod]
    public void MatchesFilter_TrimsCaseInsensitiveAndRequiresMessageCategoryOrLevelMatch()
    {
        var row = Row("12:00:00.000", "Information", "Training", "Loss improved", scopes: "needle-scope");

        Assert.IsTrue(LogsViewModel.MatchesFilter(row, " loss "));
        Assert.IsTrue(LogsViewModel.MatchesFilter(row, "TRAINING"));
        Assert.IsTrue(LogsViewModel.MatchesFilter(row, "information"));
        Assert.IsTrue(LogsViewModel.MatchesFilter(row, "   "));
        Assert.IsFalse(LogsViewModel.MatchesFilter(row, "needle-scope"));
    }

    [TestMethod]
    public void FilterProperties_RebuildVisibleLogsWithoutViewRefresh()
    {
        var vm = new LogsViewModel();
        int changes = 0;
        vm.VisibleLogsChanged += _ => changes++;
        vm.InfoLogs.Add(Row("12:00:00.000", "Information", "Training", "hello"));
        vm.DebugLogs.Add(Row("12:00:01.000", "Debug", "Dataset", "world"));
        vm.RebuildVisibleLogs();
        Assert.AreEqual(1, vm.VisibleLogs.Count);

        vm.ShowDebug = true;
        Assert.AreEqual(2, vm.VisibleLogs.Count);

        vm.Filter = "world";
        Assert.AreEqual(1, vm.VisibleLogs.Count);
        Assert.AreEqual("world", vm.VisibleLogs[0].Message);
        Assert.AreEqual(3, changes);
    }

    [TestMethod]
    public void ClearLogs_ClearsSinkAllLogBuffersAndVisibleRows()
    {
        var vm = new LogsViewModel();
        vm.Sink.Add(Entry(LogLevel.Information, "pending"));
        vm.InfoLogs.Add(Row("1", "Information", "x", "x"));
        vm.DebugLogs.Add(Row("1", "Debug", "x", "x"));
        vm.TraceLogs.Add(Row("1", "Trace", "x", "x"));
        vm.ErrorLogs.Add(Row("1", "Error", "x", "x"));
        vm.VisibleLogs.Add(Row("1", "Information", "x", "x"));

        vm.ClearLogs();

        Assert.IsFalse(vm.Sink.TryDequeue(out _));
        Assert.AreEqual(0, vm.InfoLogs.Count);
        Assert.AreEqual(0, vm.DebugLogs.Count);
        Assert.AreEqual(0, vm.TraceLogs.Count);
        Assert.AreEqual(0, vm.ErrorLogs.Count);
        Assert.AreEqual(0, vm.VisibleLogs.Count);
    }

    private static UiLogEntry Entry(LogLevel level, string message, string category = "Category", string scopes = "", DateTime? timestamp = null)
        => new()
        {
            Level = level,
            Message = message,
            Category = category,
            Scopes = scopes,
            Timestamp = timestamp ?? DateTime.Now,
            Formatted = message
        };

    private static LogRow Row(string time, string level, string category, string message, string scopes = "")
        => new() { Time = time, Level = level, Category = category, Message = message, Scopes = scopes };

    private static void AddEntries(LogsViewModel vm, LogLevel level, int count)
    {
        for (int i = 1; i <= count; i++) vm.Sink.Add(Entry(level, $"message {i}"));
    }

    private static void Drain(LogsViewModel vm)
    {
        while (vm.FlushLogs(LogFilterOptions.Defaults, out _, maxPerFlush: LogsViewModel.MaxPerFlush)) { }
    }
}
