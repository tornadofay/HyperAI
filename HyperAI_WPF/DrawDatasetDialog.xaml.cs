using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using HyperAI_WPF.Services;

namespace HyperAI_WPF;

/// <summary>
/// Lets the user paint a 2D classification dataset with the mouse.
/// Supports two or three classes; points are normalized to [-1, 1] so the
/// network sees the same space as the built-in 2D datasets.
/// </summary>
public partial class DrawDatasetDialog : Window
{
    private const double MarkerSize = 8;
    private const double MinNormalizedDistance = 0.02;
    private static readonly Brush[] ClassBrushes =
    [
        new SolidColorBrush(Color.FromRgb(0x1E, 0x90, 0xFF)),
        new SolidColorBrush(Color.FromRgb(0xFF, 0x45, 0x00)),
        new SolidColorBrush(Color.FromRgb(0x3C, 0xB3, 0x71))
    ];

    private readonly List<DrawnPoint> _points = [];
    private bool _isDrawing;
    private DrawnPoint? _lastPoint;

    public DrawDatasetDialog()
    {
        InitializeComponent();
        foreach (var brush in ClassBrushes) brush.Freeze();
        _points.AddRange(DrawnDatasetStore.Load());
        Loaded += (_, _) => RenderPoints();
    }

    public IReadOnlyList<DrawnPoint> Points => _points;

    private int ActiveClass => RdoClass2.IsChecked == true ? 2 : RdoClass1.IsChecked == true ? 1 : 0;

    private void Canvas_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        _isDrawing = true;
        DrawCanvas.CaptureMouse();
        AddPointAt(e.GetPosition(DrawCanvas));
    }

    private void Canvas_MouseLeftButtonUp(object sender, MouseButtonEventArgs e)
    {
        _isDrawing = false;
        _lastPoint = null;
        DrawCanvas.ReleaseMouseCapture();
    }

    private void Canvas_MouseLeave(object sender, MouseEventArgs e) => _lastPoint = null;

    private void Canvas_MouseMove(object sender, MouseEventArgs e)
    {
        if (!_isDrawing || e.LeftButton != MouseButtonState.Pressed) return;
        AddPointAt(e.GetPosition(DrawCanvas));
    }

    private void Canvas_SizeChanged(object sender, SizeChangedEventArgs e) => RenderPoints();

    private void AddPointAt(Point canvasPoint)
    {
        var point = ToNormalized(canvasPoint);
        if (point == null) return;

        if (_lastPoint is { } last &&
            Math.Abs(last.X - point.X) < MinNormalizedDistance &&
            Math.Abs(last.Y - point.Y) < MinNormalizedDistance)
            return;

        var drawn = new DrawnPoint(point.X, point.Y, ActiveClass);
        _points.Add(drawn);
        _lastPoint = drawn;
        RenderPoints();
    }

    private DrawnPoint? ToNormalized(Point canvasPoint)
        => NormalizePoint(canvasPoint, DrawCanvas.ActualWidth, DrawCanvas.ActualHeight, ActiveClass);

    /// <summary>Maps a canvas position (top-left origin) to the network's [-1, 1] space.</summary>
    public static DrawnPoint? NormalizePoint(Point canvasPoint, double width, double height, int label)
    {
        if (width <= 0 || height <= 0) return null;

        double x = (canvasPoint.X / width) * 2.0 - 1.0;
        double y = 1.0 - (canvasPoint.Y / height) * 2.0;
        int clampedLabel = Math.Clamp(label, 0, DrawnDatasetStore.MaxClasses - 1);
        return new DrawnPoint(Math.Clamp(x, -1.0, 1.0), Math.Clamp(y, -1.0, 1.0), clampedLabel);
    }

    private void RenderPoints()
    {
        DrawCanvas.Children.Clear();
        double width = DrawCanvas.ActualWidth;
        double height = DrawCanvas.ActualHeight;

        if (width > 0 && height > 0)
        {
            var axisBrush = new SolidColorBrush(Color.FromRgb(0xE3, 0xE6, 0xEA));
            axisBrush.Freeze();
            DrawCanvas.Children.Add(new Line { X1 = 0, Y1 = height / 2, X2 = width, Y2 = height / 2, Stroke = axisBrush, StrokeThickness = 1 });
            DrawCanvas.Children.Add(new Line { X1 = width / 2, Y1 = 0, X2 = width / 2, Y2 = height, Stroke = axisBrush, StrokeThickness = 1 });
        }

        foreach (var point in _points)
        {
            var ellipse = new Ellipse
            {
                Width = MarkerSize,
                Height = MarkerSize,
                Fill = ClassBrushes[Math.Clamp(point.Label, 0, ClassBrushes.Length - 1)]
            };
            var (canvasX, canvasY) = ToCanvas(point, width, height);
            Canvas.SetLeft(ellipse, canvasX - MarkerSize / 2);
            Canvas.SetTop(ellipse, canvasY - MarkerSize / 2);
            DrawCanvas.Children.Add(ellipse);
        }

        TxtStatus.Text = BuildStatusText();
    }

    private string BuildStatusText()
    {
        int classCount = Math.Max(2, DrawnDatasetStore.GetClassCount(_points));
        var counts = new int[classCount];
        foreach (var point in _points)
        {
            if (point.Label >= 0 && point.Label < counts.Length) counts[point.Label]++;
        }

        var parts = Enumerable.Range(0, classCount).Select(i => $"class {i}: {counts[i]}");
        return $"Points: {_points.Count} ({string.Join(", ", parts)}). Click and drag with the selected class; " +
               "a saved dataset uses the classes you actually drew.";
    }

    private static (double x, double y) ToCanvas(DrawnPoint point, double width, double height)
        => (((point.X + 1.0) / 2.0) * width, ((1.0 - point.Y) / 2.0) * height);

    private void Undo_Click(object sender, RoutedEventArgs e)
    {
        if (_points.Count == 0) return;
        _points.RemoveAt(_points.Count - 1);
        _lastPoint = null;
        RenderPoints();
    }

    private void Clear_Click(object sender, RoutedEventArgs e)
    {
        _points.Clear();
        _lastPoint = null;
        RenderPoints();
    }

    private void Save_Click(object sender, RoutedEventArgs e)
    {
        int classCount = DrawnDatasetStore.GetClassCount(_points);
        if (_points.Count < 6 || classCount < 2)
        {
            MessageBox.Show(this, "Draw at least a few points of two or three classes before saving.", "Draw Dataset");
            return;
        }

        DrawnDatasetStore.Save(_points);
        DialogResult = true;
    }

    private void Cancel_Click(object sender, RoutedEventArgs e) => DialogResult = false;
}
