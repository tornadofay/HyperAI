using System.Numerics;

namespace HyperMath.src.Utils
{
    public static class Ut<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public static T Erf(T x)
        {
            // Abramowitz and Stegun formula 7.1.26 approximation for erf(x)
            T one = T.One;
            T half = T.CreateChecked(0.5);
            T zero = T.Zero;

            // Determine the sign of x
            T sign = x.CompareTo(zero) >= 0 ? one : -one;

            // Take the absolute value of x
            x = T.Abs(x);

            // Compute t = 1 / (1 + 0.5 * x)
            T t = one / (one + half * x);

            // Precompute powers of t
            T t1 = t;                    // t^1
            T t2 = t1 * t;               // t^2
            T t3 = t2 * t;               // t^3
            T t4 = t3 * t;               // t^4
            T t5 = t4 * t;               // t^5
            T t6 = t5 * t;               // t^6
            T t7 = t6 * t;               // t^7
            T t8 = t7 * t;               // t^8
            T t9 = t8 * t;               // t^9

            // Compute the polynomial expression inside the exponential function
            T expr =
                -x * x
                - T.CreateChecked(1.26551223)
                + T.CreateChecked(1.00002368) * t1
                + T.CreateChecked(0.37409196) * t2
                + T.CreateChecked(0.09678418) * t3
                - T.CreateChecked(0.18628806) * t4
                + T.CreateChecked(0.27886807) * t5
                - T.CreateChecked(1.13520398) * t6
                + T.CreateChecked(1.48851587) * t7
                - T.CreateChecked(0.82215223) * t8
                + T.CreateChecked(0.17087277) * t9;

            // Compute tau = t * Exp(expr)
            T tau = t * T.Exp(expr);

            // Return the final result: sign * (1 - tau)
            return sign * (one - tau);
        }
    }
}
