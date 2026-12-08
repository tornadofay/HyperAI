using HyperAI.Core.Data.Layers;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;

namespace HyperAI.Core.Data.NeuralNetworks
{
    public class NeuralNetworkData<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public List<LayerData<T>> LayersData { get; set; }
        public string LossFunctionType { get; set; }
        public string OptimizerType { get; set; }
        // Include other properties if needed
    }
}
