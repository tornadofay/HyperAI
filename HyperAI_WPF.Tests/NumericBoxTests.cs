using System.ComponentModel;
using System.Runtime.ExceptionServices;
using System.Windows.Data;
using HyperAI_WPF.Controls;

namespace HyperAI_WPF.Tests;

[TestClass]
[DoNotParallelize]
public sealed class NumericBoxTests
{
    [TestMethod]
    public void IsValidPartialText_AcceptsDigitsOneSeparatorAndOptionalMinus()
    {
        Assert.IsTrue(NumericBox.IsValidPartialText("", 0, "."));
        Assert.IsTrue(NumericBox.IsValidPartialText("1", 0, "."));
        Assert.IsTrue(NumericBox.IsValidPartialText("1.", 0, "."));
        Assert.IsTrue(NumericBox.IsValidPartialText("0.05", 0, "."));
        Assert.IsTrue(NumericBox.IsValidPartialText("-5", -10, "."));
        Assert.IsTrue(NumericBox.IsValidPartialText("1,5", 0, ","));

        Assert.IsFalse(NumericBox.IsValidPartialText("abc", 0, "."));
        Assert.IsFalse(NumericBox.IsValidPartialText("1a", 0, "."));
        Assert.IsFalse(NumericBox.IsValidPartialText("1.2.3", 0, "."));
        Assert.IsFalse(NumericBox.IsValidPartialText("-5", 0, "."), "Negative values should be rejected when the minimum is non-negative.");
        Assert.IsFalse(NumericBox.IsValidPartialText("1 ", 0, "."));
    }

    [TestMethod]
    public void TextChange_UpdatesBoundSourceImmediately()
    {
        RunOnSta(() =>
        {
            var holder = new NumberHolder();
            var box = new NumericBox { Minimum = 0, Maximum = 100 };
            box.SetBinding(Wpf.Ui.Controls.NumberBox.ValueProperty, new Binding(nameof(NumberHolder.Value))
            {
                Source = holder,
                Mode = BindingMode.TwoWay
            });

            box.Text = "12.5";

            Assert.AreEqual(12.5, holder.Value);
        });
    }

    private sealed class NumberHolder : INotifyPropertyChanged
    {
        private double _value;
        public double Value
        {
            get => _value;
            set
            {
                if (Math.Abs(_value - value) < 1e-12) return;
                _value = value;
                PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(Value)));
            }
        }

        public event PropertyChangedEventHandler? PropertyChanged;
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
}
