using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;

namespace HyperAI_WPF.Views;

public partial class NetworkView : UserControl
{
    public NetworkView()
    {
        InitializeComponent();
        if (CmbNetworkPresetView.ItemsSource == null)
        {
            CmbNetworkPresetView.ItemsSource = new[] { "Recommended (Auto)", "MLP Small (fast)", "MLP Medium", "MLP Deep", "MLP Wide", "Tanh Deep", "BatchNorm + MLP", "Conv2D (image)" };
            CmbNetworkPresetView.SelectedItem = "Recommended (Auto)";
        }
    }

    public ComboBox CmbNetworkPresetView => (ComboBox)FindName("CmbNetworkPreset");
    public TextBlock TxtPresetHintView => (TextBlock)FindName("TxtPresetHint");
    public ListView GridLayersView => (ListView)FindName("GridLayers");
    public TextBlock TxtLayerValidationView => (TextBlock)FindName("TxtLayerValidation");
    public TextBlock TxtNetworkSummaryView => (TextBlock)FindName("TxtNetworkSummary");

    public event SelectionChangedEventHandler? NetworkPresetSelectionChanged;
    public event RoutedEventHandler? ApplyNetworkPresetRequested;
    public event RoutedEventHandler? AddLayerRequested;
    public event RoutedEventHandler? EditLayerRequested;
    public event RoutedEventHandler? RemoveLayerRequested;
    public event RoutedEventHandler? MoveLayerUpRequested;
    public event RoutedEventHandler? MoveLayerDownRequested;
    public event MouseButtonEventHandler? LayerRowDoubleClicked;

    private ViewModels.NetworkViewModel? Vm => DataContext as ViewModels.NetworkViewModel;

    private void NetworkPreset_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (Vm != null && CmbNetworkPresetView.SelectedItem is string preset) Vm.SelectedPreset = preset;
        NetworkPresetSelectionChanged?.Invoke(sender, e);
    }
    private void ApplyNetworkPreset_Click(object sender, RoutedEventArgs e)
    {
        if (Vm?.ApplyPresetCommand.CanExecute(null) == true) { Vm.ApplyPresetCommand.Execute(null); return; }
        ApplyNetworkPresetRequested?.Invoke(sender, e);
    }
    private void AddLayer_Click(object sender, RoutedEventArgs e)
    {
        if (Vm?.AddLayerCommand.CanExecute(null) == true) { Vm.AddLayerCommand.Execute(null); return; }
        AddLayerRequested?.Invoke(sender, e);
    }
    private void EditLayer_Click(object sender, RoutedEventArgs e)
    {
        if (Vm?.EditLayerCommand.CanExecute(null) == true) { Vm.EditLayerCommand.Execute(null); return; }
        EditLayerRequested?.Invoke(sender, e);
    }
    private void RemoveLayer_Click(object sender, RoutedEventArgs e)
    {
        if (Vm?.RemoveLayerCommand.CanExecute(null) == true) { Vm.RemoveLayerCommand.Execute(null); return; }
        RemoveLayerRequested?.Invoke(sender, e);
    }
    private void MoveLayerUp_Click(object sender, RoutedEventArgs e)
    {
        if (Vm?.MoveUpCommand.CanExecute(null) == true) { Vm.MoveUpCommand.Execute(null); return; }
        MoveLayerUpRequested?.Invoke(sender, e);
    }
    private void MoveLayerDown_Click(object sender, RoutedEventArgs e)
    {
        if (Vm?.MoveDownCommand.CanExecute(null) == true) { Vm.MoveDownCommand.Execute(null); return; }
        MoveLayerDownRequested?.Invoke(sender, e);
    }
    private void GridLayers_MouseDoubleClick(object sender, MouseButtonEventArgs e)
    {
        if (Vm?.EditLayerCommand.CanExecute(null) == true) { Vm.EditLayerCommand.Execute(null); return; }
        LayerRowDoubleClicked?.Invoke(sender, e);
    }
}
