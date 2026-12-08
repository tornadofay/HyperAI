using HyperAI.Core.Data.Layers;
using System.Numerics;

namespace HyperAI.Core.Layers
{
    public class Conv2DLayerParameters<T> : LayerParameters<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public int InChannels { get; set; }
        public int OutChannels { get; set; }
        public int KernelHeight { get; set; }
        public int KernelWidth { get; set; }
        public int Stride { get; set; } = 1;
        public int Padding { get; set; } = 0;
        public Conv2DLayerParameters() : base(LayerType.Conv2D) { }
    }

    public class FlattenLayerParameters<T> : LayerParameters<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public FlattenLayerParameters() : base(LayerType.Flatten) { }
    }
}
