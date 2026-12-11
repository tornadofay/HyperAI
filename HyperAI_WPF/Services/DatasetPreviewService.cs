using HyperAI_WPF.Models;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Services;

public sealed record DatasetPreviewResult(
    string Info,
    IReadOnlyList<(double x, double y, int label)> Points);

/// <summary>
/// Builds the dataset scatter preview without touching chart controls.
/// The dashboard view owns rendering; the view model owns the preview text.
/// </summary>
public sealed class DatasetPreviewService
{
    public DatasetPreviewResult Build(UiRunConfig config)
    {
        try
        {
            var data = DatasetFactory.Build(config);
            if (!DatasetViewModel.CanRenderScatterPreview(data.TrainData))
            {
                return new DatasetPreviewResult(
                    $"Dataset: {data.Name}. {data.Details}. Scatter preview is available for 2D feature datasets; image datasets are shown by training metrics/prediction counts.",
                    []);
            }

            var points = DatasetViewModel.BuildScatterPreview(data.TrainData, data.TrainLabels);
            return new DatasetPreviewResult(
                $"Showing {points.Count} points from {data.Name}. {data.Details}",
                points);
        }
        catch (Exception ex)
        {
            return new DatasetPreviewResult("Preview failed: " + ex.Message, []);
        }
    }
}
