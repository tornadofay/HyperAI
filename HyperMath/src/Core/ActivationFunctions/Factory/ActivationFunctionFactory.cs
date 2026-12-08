using Microsoft.Extensions.Logging;
using System.Numerics;

namespace HyperMath.src.Core.ActivationFunctions
{
    public enum ActivationFunctionType
    {
        Sigmoid,
        Relu,
        Tanh,
        Softmax,
        LeakyReLU,
        Identity,
        ArcTan,
        PReLU,
        ELU,
        SELU,
        Swish,
        GELU,
        Maxout,
        BinaryStep,
        Softplus,
        Mish,
        HardSigmoid,
        HardTanh,
        None = 99,
    }
}
namespace HyperMath.src.Core.ActivationFunctions.Factory
{
    public static class ActivationFunctionFactory<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        /// <summary>
        /// 
        /// </summary>
        /// <param name="activationFunctionType"></param>
        /// <param name="alpha">Required for ELU, LeakyReLU, PReLU Activation functions</param>
        /// <param name="pieces">Required for Maxout Activation</param>
        /// <param name="axis">Required for ELU, LeakyReLU, PReLU Activation functions</param>
        /// <returns></returns>
        /// <exception cref="NotSupportedException"></exception>
        public static IActivationFunction<T>? Create(ActivationFunctionType activationFunctionType, ILoggerFactory? loggerFactory = null, T alpha = default, int pieces = 0, int axis = -1)
        {
            return activationFunctionType switch
            {
                ActivationFunctionType.Sigmoid => new SigmoidActivation<T>(loggerFactory?.CreateLogger<SigmoidActivation<T>>()),
                ActivationFunctionType.Relu => new ReLUActivation<T>(loggerFactory?.CreateLogger<ReLUActivation<T>>()),
                ActivationFunctionType.Tanh => new TanhActivation<T>(loggerFactory?.CreateLogger<TanhActivation<T>>()),
                ActivationFunctionType.Softmax => new SoftmaxActivation<T>(axis, loggerFactory?.CreateLogger<SoftmaxActivation<T>>()),
                ActivationFunctionType.LeakyReLU => new LeakyReLUActivation<T>(alpha, loggerFactory?.CreateLogger<LeakyReLUActivation<T>>()),
                ActivationFunctionType.Identity => new IdentityActivation<T>(loggerFactory?.CreateLogger<IdentityActivation<T>>()),
                ActivationFunctionType.ArcTan => new ArcTanActivation<T>(loggerFactory?.CreateLogger<ArcTanActivation<T>>()),
                ActivationFunctionType.PReLU => new PReLUActivation<T>(alpha, loggerFactory?.CreateLogger<PReLUActivation<T>>()),
                ActivationFunctionType.ELU => new ELUActivation<T>(alpha, loggerFactory?.CreateLogger<ELUActivation<T>>()),
                ActivationFunctionType.SELU => new SELUActivation<T>(loggerFactory?.CreateLogger<SELUActivation<T>>()),
                ActivationFunctionType.Swish => new SwishActivation<T>(loggerFactory?.CreateLogger<SwishActivation<T>>()),
                ActivationFunctionType.GELU => new GELUActivation<T>(loggerFactory?.CreateLogger<GELUActivation<T>>()),
                ActivationFunctionType.Maxout => new MaxoutActivation<T>(pieces, loggerFactory?.CreateLogger<MaxoutActivation<T>>()),
                ActivationFunctionType.BinaryStep => new BinaryStepActivation<T>(loggerFactory?.CreateLogger<BinaryStepActivation<T>>()),
                ActivationFunctionType.Softplus => new SoftplusActivation<T>(loggerFactory?.CreateLogger<SoftplusActivation<T>>()),
                ActivationFunctionType.Mish => new MishActivation<T>(loggerFactory?.CreateLogger<MishActivation<T>>()),
                ActivationFunctionType.HardSigmoid => new HardSigmoidActivation<T>(loggerFactory?.CreateLogger<HardSigmoidActivation<T>>()),
                ActivationFunctionType.HardTanh => new HardTanhActivation<T>(loggerFactory?.CreateLogger<HardTanhActivation<T>>()),
                ActivationFunctionType.None => null,
                _ => throw new NotSupportedException($"Activation function {activationFunctionType} is not supported.")
            };
        }
    }
}
