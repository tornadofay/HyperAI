using System.Numerics;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public Tensor<T> ElementWiseUnaryWithAlpha(T alpha, Func<T, T, T> operation)
        {
            // Layout-safe: reuse scalar operation (contiguous fast path + strided fallback).
            return ScalarOperation(x => operation(x, alpha), OperationType.Other);
        }

        public Tensor<T> ElementWiseBinaryWithAlpha(Tensor<T> other, T alpha, Func<T, T, T, T> operation)
        {
            // Layout-safe: reuse elementwise operation (contiguous/broadcast safe paths).
            return ElementWiseOperation(other, (a, b) => operation(a, b, alpha), OperationType.Other);
        }

        public Tensor<T> LogSumExp(int axis, bool keepDims = false)
        {
           // EnsureNotDisposed();

            int ndim = shape.Length;

            if (ndim == 0)
                throw new InvalidOperationException("Cannot perform LogSumExp on a scalar tensor.");

            // Adjust negative axis values
            if (axis < 0)
                axis += ndim;

            if (axis < 0 || axis >= ndim)
                throw new ArgumentOutOfRangeException(nameof(axis), $"Axis {axis} is out of range for tensor of rank {ndim}.");

            // Find the maximum value along the specified axis for numerical stability
            Tensor<T> maxTensor = Max(axis, keepDims: true);
            Tensor<T> shiftedInput = Subtract(maxTensor);

            // Exponentiate the shifted values
            Tensor<T> expShifted = shiftedInput.ScalarOperation(x => T.Exp(x), OperationType.Other);

            // Sum of exponentials
            Tensor<T> sumExp = expShifted.Sum(axis, keepDims: true);

            // Compute log(sum_exp) + max
            Tensor<T> logSumExp = sumExp.ScalarOperation(x => T.Log(x), OperationType.Other);

            return maxTensor.Add(logSumExp);
        }

        public Tensor<T> Softmax(int axis)
        {
            //EnsureNotDisposed();

            int ndim = shape.Length;

            if (ndim == 0)
                throw new InvalidOperationException("Softmax cannot be applied on a scalar tensor.");

            //// Adjust negative axis values
            if (axis < 0)
                axis += ndim;

            if (axis < 0 || axis >= ndim)
                throw new ArgumentOutOfRangeException(nameof(axis), $"Axis {axis} is out of range for tensor of rank {ndim}.");

            // Subtract the max for numerical stability
            Tensor<T> maxTensor = Max(axis, keepDims: true);
            Tensor<T> shiftedInput = Subtract(maxTensor);

            // Exponentiate the shifted values
            Tensor<T> expShifted = shiftedInput.ScalarOperation(x => T.Exp(x), OperationType.Other);

            // Sum of exponentials
            Tensor<T> sumExp = expShifted.Sum(axis, keepDims: true);

            // Divide exponentials by the sum to get softmax probabilities
            Tensor<T> softmaxResult = expShifted.Divide(sumExp);


            return softmaxResult;
        }
    }
}
