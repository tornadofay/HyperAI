using System.Windows;

namespace HyperAI_WPF.Tests;

[TestClass]
[DoNotParallelize]
public sealed class SharedStylesTests
{
    [TestMethod]
    public void SharedStyles_ContainsReusableKeysAndDerivesFromWpfUiBaseStyles()
    {
        EnsurePackSchemeRegistered();

        // SharedStyles merges the Wpf.Ui controls dictionary so its BasedOn styles resolve standalone.
        var dictionary = new ResourceDictionary
        {
            Source = new Uri("pack://application:,,,/HyperAI_WPF;component/Styles/SharedStyles.xaml", UriKind.Absolute)
        };

        string[] keys =
        [
            "AppTabItem",
            "FormScrollViewer",
            "SectionGroupBox",
            "ChartCard",
            "AppNumberBox",
            "SecondaryButton"
        ];

        foreach (var key in keys) Assert.IsTrue(dictionary.Contains(key), $"Missing shared style key {key}.");
        foreach (var key in keys) Assert.IsNotNull(dictionary[key], $"Shared style {key} is null.");

        // Regression guard: without BasedOn these styles replace the Wpf.Ui implicit style and its
        // template, which removes NumberBox spin buttons and Button icons/theme styling.
        Assert.IsNotNull(((Style)dictionary["AppNumberBox"]!).BasedOn);
        Assert.IsNotNull(((Style)dictionary["SecondaryButton"]!).BasedOn);

        // Inline spinners stay inside the field; Compact opens a flyout that covers the value.
        var numberBoxStyle = (Style)dictionary["AppNumberBox"]!;
        var placement = numberBoxStyle.Setters
            .OfType<Setter>()
            .FirstOrDefault(s => s.Property == Wpf.Ui.Controls.NumberBox.SpinButtonPlacementModeProperty);
        Assert.IsNotNull(placement, "AppNumberBox should set SpinButtonPlacementMode.");
        Assert.AreEqual(Wpf.Ui.Controls.NumberBoxSpinButtonPlacementMode.Inline, placement.Value);
    }

    private static void EnsurePackSchemeRegistered()
    {
        // Without an Application the pack: scheme and resource assembly are not set up automatically.
        _ = System.IO.Packaging.PackUriHelper.UriSchemePack;
        try
        {
            Application.ResourceAssembly ??= typeof(HyperAI_WPF.App).Assembly;
        }
        catch (InvalidOperationException)
        {
            // Already fixed by an Application created in another test; nothing to do.
        }
    }
}
