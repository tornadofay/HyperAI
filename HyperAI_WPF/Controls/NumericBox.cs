using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using Wpf.Ui.Controls;

namespace HyperAI_WPF.Controls;

/// <summary>
/// A NumberBox that only accepts numeric keystrokes and pushes valid values to the
/// binding source while typing, so dataset previews can update live.
/// </summary>
public sealed class NumericBox : NumberBox
{
    public NumericBox()
    {
        AcceptsExpression = false;
        DataObject.AddPastingHandler(this, OnPasteText);
    }

    protected override void OnPreviewTextInput(TextCompositionEventArgs e)
    {
        if (!IsReadOnly && !IsValidPartialText(ProspectiveText(e.Text), Minimum))
            e.Handled = true;

        base.OnPreviewTextInput(e);
    }

    protected override void OnTextChanged(TextChangedEventArgs e)
    {
        base.OnTextChanged(e);

        var text = Text;
        if (!IsCompleteNumber(text)) return;
        if (!TryParse(text, out var parsed) || double.IsNaN(parsed) || double.IsInfinity(parsed)) return;

        var value = Math.Clamp(parsed, Minimum, Maximum);
        if (Value is double current && Math.Abs(current - value) < 1e-12) return;

        SetCurrentValue(ValueProperty, value);
    }

    protected override void OnValueChanged(DependencyObject d, double? oldValue)
    {
        base.OnValueChanged(d, oldValue);
        GetBindingExpression(ValueProperty)?.UpdateSource();
    }

    private void OnPasteText(object sender, DataObjectPastingEventArgs e)
    {
        if (IsReadOnly || !e.SourceDataObject.GetDataPresent(DataFormats.UnicodeText))
        {
            e.CancelCommand();
            return;
        }

        var pasted = e.SourceDataObject.GetData(DataFormats.UnicodeText) as string ?? "";
        if (!IsValidPartialText(ProspectiveText(pasted), Minimum))
            e.CancelCommand();
    }

    private string ProspectiveText(string input)
    {
        var text = Text ?? "";
        var start = Math.Clamp(SelectionStart, 0, text.Length);
        var length = Math.Clamp(SelectionLength, 0, text.Length - start);
        return text.Remove(start, length).Insert(start, input);
    }

    private bool TryParse(string text, out double value)
    {
        value = 0;
        if (NumberFormatter is INumberParser parser)
        {
            var parsed = parser.ParseDouble(text);
            if (parsed is null) return false;
            value = parsed.Value;
            return true;
        }

        return double.TryParse(text, NumberStyles.Float, CultureInfo.CurrentCulture, out value);
    }

    private bool IsCompleteNumber(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return false;

        var separator = CultureInfo.CurrentCulture.NumberFormat.NumberDecimalSeparator;
        return !text.EndsWith(separator, StringComparison.Ordinal);
    }

    /// <summary>
    /// Accepts digits, one decimal separator, and an optional leading minus when the
    /// minimum allows negative values. Incomplete text such as "-" or "1." is allowed
    /// so the user can keep typing.
    /// </summary>
    public static bool IsValidPartialText(string text, double minimum, string? decimalSeparator = null)
    {
        if (string.IsNullOrEmpty(text)) return true;

        var separator = string.IsNullOrEmpty(decimalSeparator)
            ? CultureInfo.CurrentCulture.NumberFormat.NumberDecimalSeparator
            : decimalSeparator;

        int index = 0;
        if (text[0] == '-')
        {
            if (minimum >= 0) return false;
            index = 1;
        }

        bool seenSeparator = false;
        for (; index < text.Length; index++)
        {
            char c = text[index];
            if (c is >= '0' and <= '9') continue;

            if (!seenSeparator && separator.Length > 0 &&
                string.CompareOrdinal(text, index, separator, 0, separator.Length) == 0)
            {
                seenSeparator = true;
                index += separator.Length - 1;
                continue;
            }

            return false;
        }

        return true;
    }
}
