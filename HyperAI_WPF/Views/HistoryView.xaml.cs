using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;

namespace HyperAI_WPF.Views;

public partial class HistoryView : UserControl
{
    public HistoryView()
    {
        InitializeComponent();
    }

    public ListView GridHistoryView => (ListView)FindName("GridHistory");

    private void ClearHistory_Click(object sender, RoutedEventArgs e)
    {
        if (DataContext is HyperAI_WPF.ViewModels.HistoryViewModel vm)
        {
            if (vm.ClearHistoryCommand.CanExecute(null))
                vm.ClearHistoryCommand.Execute(null);
            return;
        }
    }
}
