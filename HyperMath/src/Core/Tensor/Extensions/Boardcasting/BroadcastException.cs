using System.Numerics;
using System.Text;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
       where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public class BroadcastException : ArgumentException
        {
            public int[] ShapeA { get; }
            public int[] ShapeB { get; }
            public int? FailedDimension { get; }

            public BroadcastException(string message, int[] shapeA, int[] shapeB, int? failedDimension = null)
                : base(message)
            {
                ShapeA = shapeA;
                ShapeB = shapeB;
                FailedDimension = failedDimension;
            }

            public override string ToString()
            {
                var builder = new StringBuilder(Message)
                    .AppendLine()
                    .AppendLine($"Shape A: [{string.Join(", ", ShapeA)}]")
                    .AppendLine($"Shape B: [{string.Join(", ", ShapeB)}]");

                if (FailedDimension.HasValue)
                {
                    builder.AppendLine($"Failed at dimension: {FailedDimension.Value}");
                }

                if (StackTrace != null)
                {
                    builder.AppendLine("Stack trace:")
                           .AppendLine(StackTrace);
                }

                return builder.ToString();
            }
        }
    }
}
