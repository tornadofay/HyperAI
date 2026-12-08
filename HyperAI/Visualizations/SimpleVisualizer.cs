using HyperAI.Core.Layers;
using HyperAI.Core.NeuralNetworks;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;

namespace HyperAI.Visualizations
{
    public class SimpleVisualizer<T> : IVisualizer<T>
         where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public string GetNetworkVisualization(NeuralNetwork<T> network)
        {
            return network.GetNetworkSummary();
        }

        public string GetLayerVisualization(ILayer<T> layer)
        {
            return layer.GetSummary();
        }
    }
}
