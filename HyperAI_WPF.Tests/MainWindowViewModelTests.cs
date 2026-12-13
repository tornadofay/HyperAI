using HyperAI_WPF.Models;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class MainWindowViewModelTests
{
    [TestMethod]
    public void Constructor_ComposesChildViewModels()
    {
        var vm = CreateVm();

        Assert.IsNotNull(vm.Network);
        Assert.IsNotNull(vm.Dataset);
        Assert.IsNotNull(vm.Training);
        Assert.IsNotNull(vm.Progress);
        Assert.IsNotNull(vm.Logs);
        Assert.IsNotNull(vm.History);
        Assert.IsNotNull(vm.Results);
        Assert.IsNotNull(vm.Test);
        Assert.IsNotNull(vm.TrainingConfiguration);
    }

    [TestMethod]
    public async Task RunCommand_ExecutesRunAndPreventsReentrantRun()
    {
        var calls = 0;
        var gate = new TaskCompletionSource();
        var vm = CreateVm(run: async () =>
        {
            calls++;
            await gate.Task;
        });

        var first = vm.RunCommand.ExecuteAsync();
        Assert.IsFalse(vm.RunCommand.CanExecute(null)); // reentrancy blocked while first is pending
        var second = vm.RunCommand.ExecuteAsync(); // should no-op
        await second;
        Assert.AreEqual(1, calls);

        gate.SetResult();
        await first;
        Assert.IsTrue(vm.RunCommand.CanExecute(null));
    }

    [TestMethod]
    public void SyncCommands_InvokeSuppliedActions()
    {
        var calls = new List<string>();
        var vm = CreateVm(
            stop: () => calls.Add("stop"),
            resetDefaults: () => calls.Add("reset"),
            clearChart: () => calls.Add("clearChart"),
            clearLogs: () => calls.Add("clearLogs"),
            saveConfig: () => calls.Add("save"),
            loadConfig: () => calls.Add("load"),
            exportResult: () => calls.Add("export"));

        vm.StopCommand.Execute(null);
        vm.ResetDefaultsCommand.Execute(null);
        vm.ClearChartCommand.Execute(null);
        vm.ClearLogsCommand.Execute(null);
        vm.SaveConfigCommand.Execute(null);
        vm.LoadConfigCommand.Execute(null);
        vm.ExportResultCommand.Execute(null);

        CollectionAssert.AreEqual(
            new[] { "stop", "reset", "clearChart", "clearLogs", "save", "load", "export" },
            calls);
    }

    [TestMethod]
    public void StopCommand_CanExecuteOnlyWhenTrainingCanStop()
    {
        var vm = CreateVm();

        Assert.IsFalse(vm.StopCommand.CanExecute(null));
        vm.Training.SetState(RunState.Running);
        Assert.IsTrue(vm.StopCommand.CanExecute(null));
        vm.Training.SetState(RunState.Cancelling);
        Assert.IsFalse(vm.StopCommand.CanExecute(null));
    }

    [TestMethod]
    public void RunCommand_CanExecuteUnlessTrainingIsRunning()
    {
        var vm = CreateVm();

        Assert.IsTrue(vm.RunCommand.CanExecute(null));
        vm.Training.SetState(RunState.Running);
        Assert.IsFalse(vm.RunCommand.CanExecute(null));
        vm.Training.SetState(RunState.Cancelling);
        Assert.IsFalse(vm.RunCommand.CanExecute(null));
    }

    [TestMethod]
    public void ExportResultCommand_CanExecuteOnlyWithCompletedResult()
    {
        var vm = CreateVm();

        Assert.IsFalse(vm.ExportResultCommand.CanExecute(null));
    }

    [TestMethod]
    public async Task ContinueTrainingCommand_RequiresATrainedNetworkAndExecutes()
    {
        var calls = 0;
        var vm = CreateVm(continueTraining: () => { calls++; return Task.CompletedTask; });

        Assert.IsFalse(vm.HasTrainedNetwork);
        Assert.IsFalse(vm.ContinueTrainingCommand.CanExecute(null));

        vm.HasTrainedNetwork = true;
        Assert.IsTrue(vm.ContinueTrainingCommand.CanExecute(null));

        await vm.ContinueTrainingCommand.ExecuteAsync();
        Assert.AreEqual(1, calls);

        vm.Training.SetState(RunState.Running);
        Assert.IsFalse(vm.ContinueTrainingCommand.CanExecute(null), "Continuing is blocked while a run is active.");

        vm.Training.SetState(RunState.Completed);
        vm.HasTrainedNetwork = false;
        Assert.IsFalse(vm.ContinueTrainingCommand.CanExecute(null), "The command hides when no trained network is available.");
    }

    private static MainWindowViewModel CreateVm(
        Func<Task>? run = null,
        Func<Task>? continueTraining = null,
        Action? stop = null,
        Action? resetDefaults = null,
        Action? clearChart = null,
        Action? clearLogs = null,
        Action? saveConfig = null,
        Action? loadConfig = null,
        Action? exportResult = null)
    {
        return new MainWindowViewModel(
            run ?? (() => Task.CompletedTask),
            continueTraining ?? (() => Task.CompletedTask),
            stop ?? (() => { }),
            resetDefaults ?? (() => { }),
            clearChart ?? (() => { }),
            clearLogs ?? (() => { }),
            saveConfig ?? (() => { }),
            loadConfig ?? (() => { }),
            exportResult ?? (() => { }));
    }
}

public sealed class RelayCommandTests
{
    [TestMethod]
    public void RelayCommand_ExecutesAndReportsCanExecute()
    {
        var calls = 0;
        var canExecute = true;
        var command = new RelayCommand(() => calls++, () => canExecute);
        var canExecuteChanged = 0;
        command.CanExecuteChanged += (_, _) => canExecuteChanged++;

        command.Execute(null);
        Assert.AreEqual(1, calls);
        Assert.IsTrue(command.CanExecute(null));

        canExecute = false;
        Assert.IsFalse(command.CanExecute(null));

        command.RaiseCanExecuteChanged();
        Assert.AreEqual(1, canExecuteChanged);
    }

    [TestMethod]
    public void RelayCommand_ConstructorRequiresExecute()
    {
        Assert.ThrowsException<ArgumentNullException>(() => new RelayCommand(null!));
    }
}

public sealed class AsyncRelayCommandTests
{
    [TestMethod]
    public async Task AsyncRelayCommand_PreventsReentrancyAndRunsSequentially()
    {
        var calls = 0;
        var gate = new TaskCompletionSource();
        var command = new AsyncRelayCommand(async () =>
        {
            calls++;
            await gate.Task;
        });

        var first = command.ExecuteAsync();
        var second = command.ExecuteAsync();
        await second;

        Assert.AreEqual(1, calls);
        Assert.IsFalse(command.CanExecute(null));

        gate.SetResult();
        await first;
        Assert.IsTrue(command.CanExecute(null));
    }

    [TestMethod]
    public async Task AsyncRelayCommand_HonorsExternalCanExecute()
    {
        var calls = 0;
        var canExecute = false;
        var command = new AsyncRelayCommand(() =>
        {
            calls++;
            return Task.CompletedTask;
        }, () => canExecute);

        await command.ExecuteAsync();
        Assert.AreEqual(0, calls);

        canExecute = true;
        await command.ExecuteAsync();
        Assert.AreEqual(1, calls);
    }

    [TestMethod]
    public void AsyncRelayCommand_ConstructorRequiresExecute()
    {
        Assert.ThrowsException<ArgumentNullException>(() => new AsyncRelayCommand(null!));
    }
}
