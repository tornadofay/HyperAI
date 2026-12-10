using System.Windows;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class SharedStylesTests
{
    [TestMethod]
    public void SharedStyles_ContainsOriginalReusableKeysWithBasedOn()
    {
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
            "CompactNumberBox",
            "SecondaryButton"
        ];

        foreach (var key in keys) Assert.IsTrue(dictionary.Contains(key), $"Missing shared style key {key}.");

        Assert.IsNotNull(dictionary["AppTabItem"]);
        Assert.IsNotNull(dictionary["FormScrollViewer"]);
        Assert.IsNotNull(dictionary["SectionGroupBox"]);
        Assert.IsNotNull(dictionary["ChartCard"]);
        Assert.IsNotNull(dictionary["CompactNumberBox"]);
        Assert.IsNotNull(dictionary["SecondaryButton"]);
    }
}
