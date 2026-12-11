using System.Windows.Controls;
using System.Windows.Input;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Views;

public partial class NetworkView : UserControl
{
    public NetworkView()
    {
        InitializeComponent();
    }

    public ComboBox CmbNetworkPresetView => (ComboBox)FindName("CmbNetworkPreset");
    public TextBlock TxtPresetHintView => (TextBlock)FindName("TxtPresetHint");
    public ListView GridLayersView => (ListView)FindName("GridLayers");
    public TextBlock TxtLayerValidationView => (TextBlock)FindName("TxtLayerValidation");
    public TextBlock TxtNetworkSummaryView => (TextBlock)FindName("TxtNetworkSummary");

    private NetworkViewModel? Vm => DataContext as NetworkViewModel;

    private void GridLayers_MouseDoubleClick(object sender, MouseButtonEventArgs e)
    {
        if (Vm?.EditLayerCommand.CanExecute(null) == true) Vm.EditLayerCommand.Execute(null);
    }
}
