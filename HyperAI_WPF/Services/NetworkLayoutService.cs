using HyperAI_WPF.Models;

namespace HyperAI_WPF.Services;

public static class NetworkLayoutService
{
    public static LayerRow CopyLayerRow(LayerRow src, int? inputSize = null, int? outputSize = null)
    {
        return new LayerRow(src.Type, inputSize ?? src.InputSize, outputSize ?? src.OutputSize, src.Activation, src.Initializer, src.DropoutRate, src.Momentum, src.Epsilon)
        {
            KernelSize = src.KernelSize,
            Stride = src.Stride,
            Padding = src.Padding
        };
    }

    public static LayerRow CloneLayer(LayerRow row) => CopyLayerRow(row);

    public static void SyncLayerSizes(IList<LayerRow> layers, int changedIndex)
    {
        if (changedIndex < 0 || changedIndex >= layers.Count) return;
        bool hasConv = layers.Any(l => l.Type == "Conv2D" || l.Type == "Flatten");

        // Forward pass: propagate output size to next layer input/features.
        for (int i = 0; i < layers.Count - 1; i++)
        {
            int curOut = GetEffectiveOutputSize(layers, i);
            var next = layers[i + 1];

            if (next.Type == "Dense" && curOut > 0 && next.InputSize != curOut)
            {
                // Don't overwrite manually-set Dense input after Flatten/Conv2D (shape depends on spatial dims).
                if (hasConv && (layers[i].Type == "Flatten" || layers[i].Type == "Conv2D")) continue;
                layers[i + 1] = CopyLayerRow(next, inputSize: curOut);
            }
            else if (next.Type == "BatchNorm" && curOut > 0 && next.OutputSize != curOut)
                layers[i + 1] = CopyLayerRow(next, outputSize: curOut);
            else if (next.Type == "Dropout" && curOut > 0 && next.OutputSize != curOut)
                layers[i + 1] = CopyLayerRow(next, outputSize: curOut);
        }

        // Backward pass from changed layer: if user edited a Dense input, adjust previous Dense/BatchNorm output.
        var changed = layers[changedIndex];
        if (changed.Type == "Dense" && changedIndex > 0)
        {
            var prev = layers[changedIndex - 1];
            if (prev.Type == "Dense" && prev.OutputSize != changed.InputSize)
                layers[changedIndex - 1] = CopyLayerRow(prev, outputSize: changed.InputSize);
            else if (prev.Type == "BatchNorm" && prev.OutputSize != changed.InputSize)
                layers[changedIndex - 1] = CopyLayerRow(prev, outputSize: changed.InputSize);
        }
    }

    public static int GetEffectiveOutputSize(IList<LayerRow> layers, int index)
    {
        for (int i = index; i >= 0; i--)
        {
            var l = layers[i];
            if (l.Type == "Dense" || l.Type == "BatchNorm") return l.OutputSize;
            // Dropout passes through; keep looking back.
        }
        return layers[index].OutputSize;
    }

    public static int GetLayerOutputSize(LayerRow layer) => layer.Type switch
    {
        "Dense" => layer.OutputSize,
        "BatchNorm" => layer.OutputSize,
        _ => layer.OutputSize
    };
}
