using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using HyperAI_WPF.Services;

namespace HyperAI_WPF;

/// <summary>
/// Lets the user paint a binary 2D classification dataset with the mouse.
/// Points are normalized to [-1, 1] so the network sees the same space as the
/// built-in 2D datasets.
/// </summary>
public partial class DrawDatasetDialog : Window
{
    private const double MarkerSize = 8;
    private const double MinNormalizedDistance = 0.02;
    private static readonly Brush Class0Brush = new SolidColorBrush(Color.FromRgb(0x1E, 0x90, 0xFF));
    private static readonly Brush Class1Brush = new SolidColorBrush(Color.FromRgb(0xFF, 0x45, 0x00));

    private readonly List<DrawnPoint> _points = [];
    private bool _isDrawing;
    private DrawnPoint? _lastPoint;

    public DrawDatasetDialog()
    {
        InitializeComponent();
        Class0Brush.Freeze();
        Class1Brush.Freeze();
        _points.AddRange(DrawnDatasetStore.Load());
        Loaded += (_, _) => RenderPoints();
    }

    public IReadOnlyList<DrawnPoint> Points => _points;

    private int ActiveClass => RdoClass1.IsChecked == true ? 1 : 0;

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
        return new DrawnPoint(Math.Clamp(x, -1.0, 1.0), Math.Clamp(y, -1.0, 1.0), label <= 0 ? 0 : 1);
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
                Fill = point.Label == 0 ? Class0Brush : Class1Brush
            };
            var (canvasX, canvasY) = ToCanvas(point, width, height);
            Canvas.SetLeft(ellipse, canvasX - MarkerSize / 2);
            Canvas.SetTop(ellipse, canvasY - MarkerSize / 2);
            DrawCanvas.Children.Add(ellipse);
        }

        int class0 = _points.Count(p => p.Label == 0);
        int class1 = _points.Count - class0;
        TxtStatus.Text = $"Points: {_points.Count} (class 0: {class0}, class 1: {class1}). " +
                         "Click and drag to draw; the dataset is stretched to fill the plot when saved.";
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
        int class0 = _points.Count(p => p.Label == 0);
        int class1 = _points.Count - class0;
        if (_points.Count < 4 || class0 == 0 || class1 == 0)
        {
            MessageBox.Show(this, "Draw at least a few points of both classes before saving.", "Draw Dataset");
            return;
        }

        DrawnDatasetStore.Save(_points);
        DialogResult = true;
    }

    private void Cancel_Click(object sender, RoutedEventArgs e) => DialogResult = false;
}
