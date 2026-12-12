using System.Runtime.ExceptionServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;

namespace HyperAI_WPF.Tests;

[TestClass]
[DoNotParallelize]
public sealed class SharedStylesTests
{
    [TestMethod]
    public void SharedStyles_ContainsReusableKeysAndDerivesFromWpfUiBaseStyles()
    {
        // SharedStyles merges the Wpf.Ui controls dictionary so its BasedOn styles resolve standalone.
        var dictionary = LoadSharedStyles();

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

        // The custom template avoids the Wpf.Ui clear button and compact flyout that covered the value.
        var numberBoxStyle = (Style)dictionary["AppNumberBox"]!;
        var template = numberBoxStyle.Setters
            .OfType<Setter>()
            .FirstOrDefault(s => s.Property == System.Windows.Controls.Control.TemplateProperty);
        Assert.IsNotNull(template, "AppNumberBox should provide a simple custom template.");
        Assert.IsNull(numberBoxStyle.Setters
            .OfType<Setter>()
            .FirstOrDefault(s => s.Property == Wpf.Ui.Controls.NumberBox.SpinButtonPlacementModeProperty),
            "AppNumberBox should not rely on the Wpf.Ui compact/inline placement modes.");
    }

    [TestMethod]
    public void AppNumberBoxTemplate_HasNoClearButtonAndStacksSpinnerButtons()
    {
        RunOnSta(() =>
        {
            var dictionary = LoadSharedStyles();
            var box = new Wpf.Ui.Controls.NumberBox
            {
                Style = (Style)dictionary["AppNumberBox"]!
            };

            box.ApplyTemplate();

            Assert.IsNull(box.Template.FindName("PART_ClearButton", box), "The clear button should not cover the value.");
            var increment = box.Template.FindName("PART_InlineIncrementButton", box) as RepeatButton;
            var decrement = box.Template.FindName("PART_InlineDecrementButton", box) as RepeatButton;
            Assert.IsNotNull(increment, "Missing inline increment button.");
            Assert.IsNotNull(decrement, "Missing inline decrement button.");
            Assert.AreEqual(0, Grid.GetRow(increment), "Increment should be the top spinner button.");
            Assert.AreEqual(1, Grid.GetRow(decrement), "Decrement should be the bottom spinner button.");
        });
    }

    private static ResourceDictionary LoadSharedStyles()
    {
        EnsurePackSchemeRegistered();
        return new ResourceDictionary
        {
            Source = new Uri("pack://application:,,,/HyperAI_WPF;component/Styles/SharedStyles.xaml", UriKind.Absolute)
        };
    }

    private static void RunOnSta(Action action)
    {
        Exception? error = null;
        var thread = new Thread(() =>
        {
            try { action(); }
            catch (Exception ex) { error = ex; }
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        thread.Join();

        if (error != null) ExceptionDispatchInfo.Capture(error).Throw();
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
