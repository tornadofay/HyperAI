using System.Windows;
using HyperAI_WPF.Models;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF;

public partial class LayerEditorDialog : Window
{
    public LayerRow? Result { get; private set; }
    public LayerEditorViewModel ViewModel { get; }

    public LayerEditorDialog(LayerRow? existing = null, int suggestedFeatures = 0)
    {
        InitializeComponent();
        ViewModel = new LayerEditorViewModel(existing, suggestedFeatures);
        DataContext = ViewModel;
    }

    private void Save_Click(object sender, RoutedEventArgs e)
    {
        Result = ViewModel.BuildResult();
        DialogResult = true;
    }

    private void Cancel_Click(object sender, RoutedEventArgs e)
    {
        DialogResult = false;
    }
}
