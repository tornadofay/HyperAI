using System.Windows;
using System.Windows.Controls;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Views;

public partial class LogsView : UserControl
{
    public LogsView()
    {
        InitializeComponent();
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

    public void Refresh()
    {
        if (Vm == null || GridLogsView == null) return;
        var scrollToBottom = Vm.RefreshVisibleLogs(Vm.CaptureFilterOptions());
        Render(scrollToBottom);
    }

    public void FlushFromSink()
    {
        if (Vm == null) return;
        if (!Vm.FlushLogs(Vm.CaptureFilterOptions(), out var scrollToBottom)) return;
        Render(scrollToBottom);
    }

    public void Clear()
    {
        Vm?.ClearLogs();
        if (GridLogsView != null)
            GridLogsView.ItemsSource = Vm?.VisibleLogs;
    }

    private void Render(bool scrollToBottom)
    {
        if (Vm == null || GridLogsView == null) return;
        GridLogsView.ItemsSource = Vm.VisibleLogs;
        if (scrollToBottom && Vm.VisibleLogs.Count > 0) GridLogsView.ScrollIntoView(Vm.VisibleLogs[^1]);
    }

    private void LogFilterText_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (!IsLoaded) return;
        Refresh();
    }

    private void LogFilter_TextChanged(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded) return;
        Refresh();
    }

    private void LogColumns_Click(object sender, RoutedEventArgs e)
        => ColumnsRequested?.Invoke(sender as FrameworkElement);
}
