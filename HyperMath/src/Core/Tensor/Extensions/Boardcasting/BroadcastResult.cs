using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public class BroadcastResult
        {
            public int[] ResultShape { get; }
            public int[] StridesA { get; }
            public int[] StridesB { get; }

            public BroadcastResult(int[] resultShape, int[] stridesA, int[] stridesB)
            {
                ResultShape = resultShape;
                StridesA = stridesA;
                StridesB = stridesB;
            }
        }
    }
}
