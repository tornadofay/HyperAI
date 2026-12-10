using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;

namespace HyperAI_WPF;

public sealed class GridColumnsEditor
{
    private readonly string _settingsFilePath;
    private readonly Dictionary<ListView, List<GridViewColumn>> _allColumns = new();

    public GridColumnsEditor(string? settingsFilePath = null)
    {
        _settingsFilePath = settingsFilePath ?? DefaultUiSettingsFilePath;
    }

    public static string DefaultUiSettingsFilePath
    {
        get
        {
            var dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "HyperAI");
            Directory.CreateDirectory(dir);
            return Path.Combine(dir, "ui-settings.json");
        }
    }

    public List<GridViewColumn> GetAllColumns(ListView list)
    {
        if (_allColumns.TryGetValue(list, out var cols)) return cols;
        if (list.View is not GridView gv) return new();
        cols = gv.Columns.ToList();
        _allColumns[list] = cols;
        return cols;
    }

    public static bool IsColumnVisible(ListView list, GridViewColumn col)
        => list.View is GridView gv && gv.Columns.Contains(col);

    public static void SetColumnVisible(ListView list, List<GridViewColumn> allCols, GridViewColumn col, bool visible)
    {
        if (list.View is not GridView gv) return;
        bool isVisible = gv.Columns.Contains(col);
        if (visible && !isVisible)
        {
            // insert at original position
            int targetIndex = allCols.IndexOf(col);
            int insertAt = 0;
            for (int i = 0; i < targetIndex; i++)
            {
                if (gv.Columns.Contains(allCols[i])) insertAt++;
            }
            gv.Columns.Insert(Math.Min(insertAt, gv.Columns.Count), col);
        }
        else if (!visible && isVisible)
        {
            gv.Columns.Remove(col);
        }
    }

    public void Save(ListView logsList, ListView historyList)
    {
        try
        {
            var s = new UiSettings();
            var logsAll = GetAllColumns(logsList);
            foreach (var col in logsAll) s.LogColumns[col.Header?.ToString() ?? ""] = IsColumnVisible(logsList, col);
            var histAll = GetAllColumns(historyList);
            foreach (var col in histAll) s.HistoryColumns[col.Header?.ToString() ?? ""] = IsColumnVisible(historyList, col);
            var json = JsonSerializer.Serialize(s, new JsonSerializerOptions { WriteIndented = true });

            var dir = Path.GetDirectoryName(_settingsFilePath);
            if (!string.IsNullOrWhiteSpace(dir)) Directory.CreateDirectory(dir);
            File.WriteAllText(_settingsFilePath, json);
        }
        catch { }
    }

    public void Load(ListView logsList, ListView historyList)
    {
        try
        {
            if (!File.Exists(_settingsFilePath)) return;
            var json = File.ReadAllText(_settingsFilePath);
            var s = JsonSerializer.Deserialize<UiSettings>(json);
            if (s == null) return;
            ApplyColumnSettings(logsList, s.LogColumns);
            ApplyColumnSettings(historyList, s.HistoryColumns);
        }
        catch { }
    }

    public void ApplyColumnSettings(ListView list, Dictionary<string, bool> settings)
    {
        if (settings == null) return;
        var all = GetAllColumns(list);
        foreach (var col in all)
        {
            var key = col.Header?.ToString() ?? "";
            if (settings.TryGetValue(key, out var visible))
                SetColumnVisible(list, all, col, visible);
        }
    }

    public Popup ShowColumnsEditor(ListView list, FrameworkElement? anchor = null, Action? save = null)
    {
        var all = GetAllColumns(list);
        var sp = new StackPanel { Margin = new Thickness(10) };
        sp.Children.Add(new TextBlock { Text = "Columns", FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 0, 0, 8) });
        foreach (var col in all)
        {
            var captured = col;
            var cb = new CheckBox { Content = col.Header?.ToString() ?? "(column)", IsChecked = IsColumnVisible(list, captured), Margin = new Thickness(0, 3, 0, 3), MinWidth = 140 };
            cb.Checked += (_, _) => { SetColumnVisible(list, all, captured, true); save?.Invoke(); };
            cb.Unchecked += (_, _) => { SetColumnVisible(list, all, captured, false); save?.Invoke(); };
            sp.Children.Add(cb);
        }
        var border = new Border
        {
            Background = (System.Windows.Media.Brush)list.FindResource("ApplicationBackgroundBrush"),
            BorderBrush = (System.Windows.Media.Brush)list.FindResource("ControlElevationBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(8),
            Child = sp,
            Padding = new Thickness(4),
            MinWidth = 180
        };
        var popup = new Popup
        {
            PlacementTarget = anchor ?? (FrameworkElement)list,
            Placement = PlacementMode.Bottom,
            StaysOpen = false,
            Child = border,
            AllowsTransparency = true,
            PopupAnimation = PopupAnimation.Fade
        };
        popup.IsOpen = true;
        return popup;
    }

    public sealed class UiSettings
    {
        public Dictionary<string, bool> LogColumns { get; set; } = new();
        public Dictionary<string, bool> HistoryColumns { get; set; } = new();
    }
}
