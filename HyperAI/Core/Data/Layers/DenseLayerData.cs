using HyperMath.src.Core.ActivationFunctions;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;

namespace HyperAI.Core.Data.Layers
{
    public class DenseLayerData<T> : LayerData<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public string Type { get; set; } // Fully qualified type name
        public string Name { get; set; }
        public int NumInputs { get; set; }
        public int NumOutputs { get; set; }
        public T[] Weights { get; set; }
        public T[] Biases { get; set; }
        public int[] WeightShape { get; set; }
        public int[] BiasShape { get; set; }

        public T ActivationAlpha { get; set; }
        public ActivationFunctionType ActivationFunctionType { get; set; }
    }
}
