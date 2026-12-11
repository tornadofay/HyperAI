using System.Windows;
using System.Windows.Controls;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Views;

public partial class LogsView : UserControl
{
    private LogsViewModel? _observedViewModel;

    public LogsView()
    {
        InitializeComponent();
        DataContextChanged += (_, _) => AttachViewModel();
        Loaded += (_, _) => AttachViewModel();
        Unloaded += (_, _) => DetachViewModel();
    }

    public ListView GridLogsView => (ListView)FindName("GridLogs");
    public ComboBox CmbLogLevelView => (ComboBox)FindName("CmbLogLevel");
    public CheckBox ChkLogInfoView => (CheckBox)FindName("ChkLogInfo");
    public CheckBox ChkLogDebugView => (CheckBox)FindName("ChkLogDebug");
    public CheckBox ChkLogTraceView => (CheckBox)FindName("ChkLogTrace");
    public CheckBox ChkLogWarnView => (CheckBox)FindName("ChkLogWarn");
    public CheckBox ChkAutoScrollLogsView => (CheckBox)FindName("ChkAutoScrollLogs");
    public Wpf.Ui.Controls.TextBox TxtFilterLogsView => (Wpf.Ui.Controls.TextBox)FindName("TxtFilterLogs");

    public Action<FrameworkElement?>? ColumnsRequested { get; set; }

    private LogsViewModel? Vm => DataContext as LogsViewModel;

    private void AttachViewModel()
    {
        var vm = Vm;
        if (ReferenceEquals(_observedViewModel, vm)) return;

        DetachViewModel();
        _observedViewModel = vm;
        if (_observedViewModel != null)
            _observedViewModel.VisibleLogsChanged += Render;
    }

    private void DetachViewModel()
    {
        if (_observedViewModel == null) return;
        _observedViewModel.VisibleLogsChanged -= Render;
        _observedViewModel = null;
    }

    public void Refresh() => Vm?.RebuildVisibleLogs();

    public void FlushFromSink() => Vm?.FlushLogs(Vm.CaptureFilterOptions(), out _);

    public void Clear() => Vm?.ClearLogs();

    private void Render(bool scrollToBottom)
    {
        if (Vm == null || GridLogsView == null) return;
        if (scrollToBottom && Vm.VisibleLogs.Count > 0) GridLogsView.ScrollIntoView(Vm.VisibleLogs[^1]);
    }

    private void LogColumns_Click(object sender, RoutedEventArgs e)
        => ColumnsRequested?.Invoke(sender as FrameworkElement);
}
