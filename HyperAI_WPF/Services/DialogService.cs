using Microsoft.Win32;
using System.Windows;

namespace HyperAI_WPF.Services;

public interface IDialogService
{
    string? OpenFile(string filter, string? title = null);
    string? SaveFile(string filter, string? fileName = null, string? title = null);
    void ShowInfo(string message, string title);
    void ShowWarning(string message, string title);
    void ShowError(string message, string title);
    HyperAI_WPF.Models.LayerRow? EditLayer(HyperAI_WPF.Models.LayerRow template, int suggestedSize, string title);
}

public sealed class DialogService : IDialogService
{
    private readonly Window _owner;
    public DialogService(Window owner) => _owner = owner;

    public string? OpenFile(string filter, string? title = null)
    {
        var dlg = new OpenFileDialog { Filter = filter, Title = title ?? "Open" };
        return dlg.ShowDialog(_owner) == true ? dlg.FileName : null;
    }

    public string? SaveFile(string filter, string? fileName = null, string? title = null)
    {
        var dlg = new SaveFileDialog { Filter = filter, FileName = fileName ?? "", Title = title ?? "Save" };
        return dlg.ShowDialog(_owner) == true ? dlg.FileName : null;
    }

    public void ShowInfo(string message, string title) => MessageBox.Show(_owner, message, title, MessageBoxButton.OK, MessageBoxImage.Information);
    public void ShowWarning(string message, string title) => MessageBox.Show(_owner, message, title, MessageBoxButton.OK, MessageBoxImage.Warning);
    public void ShowError(string message, string title) => MessageBox.Show(_owner, message, title, MessageBoxButton.OK, MessageBoxImage.Error);

    public HyperAI_WPF.Models.LayerRow? EditLayer(HyperAI_WPF.Models.LayerRow template, int suggestedSize, string title)
    {
        var dlg = new LayerEditorDialog(template, suggestedSize) { Owner = _owner, Title = title };
        return dlg.ShowDialog() == true ? dlg.Result : null;
    }
}
