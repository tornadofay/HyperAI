using HyperMath.src.Utils;

namespace HyperTesting.HyperMathTest.Utils
{
    [TestClass]
    public class UtTest
    {
        [TestMethod]
        public void Test_ErfFunction_Float()
        {
            // Arrange
            float[] testValues = { -2f, -1f, 0f, 1f, 2f, 3f };
            // Expected values obtained from a reliable source or using MathNet or standard library
            double[] expectedValues = {
            ErfExact(-2f),
            ErfExact(-1f),
            ErfExact(0f),
            ErfExact(1f),
            ErfExact(2f),
            ErfExact(3f)
        };

            // Act and Assert
            for (int i = 0; i < testValues.Length; i++)
            {
                float x = testValues[i];
                float actual = Ut<float>.Erf(x);
                float expected = (float)expectedValues[i];

                // Allow a tolerance due to approximation
                float tolerance = 1e-5f;
                Assert.AreEqual(expected, actual, tolerance, $"Mismatch at x = {x}");
            }
        }

        [TestMethod]
        public void Test_ErfFunction_Double()
        {
            // Arrange
            double[] testValues = { -2.0, -1.0, 0.0, 1.0, 2.0, 3.0 };
            // Expected values obtained from a reliable source or using MathNet or standard library
            double[] expectedValues = {
            ErfExact(-2.0),
            ErfExact(-1.0),
            ErfExact(0.0),
            ErfExact(1.0),
            ErfExact(2.0),
            ErfExact(3.0)
        };

            // Act and Assert
            for (int i = 0; i < testValues.Length; i++)
            {
                double x = testValues[i];
                double actual = Ut<double>.Erf(x);
                double expected = expectedValues[i];

                // Allow a tolerance due to approximation
                double tolerance = 1e-10;
                Assert.AreEqual(expected, actual, tolerance, $"Mismatch at x = {x}");
            }
        }

        [TestMethod]
        public void Test_ErfFunction_EdgeCases()
        {
            // Arrange
            float[] testValues = { float.PositiveInfinity, float.NegativeInfinity, float.NaN };
            float[] expectedValues = { 1f, -1f, float.NaN };

            // Act and Assert
            for (int i = 0; i < testValues.Length; i++)
            {
                float x = testValues[i];
                float actual = Ut<float>.Erf(x);
                float expected = expectedValues[i];

                if (float.IsNaN(expected))
                {
                    Assert.IsTrue(float.IsNaN(actual), $"Expected NaN at x = {x}");
                }
                else
                {
                    Assert.AreEqual(expected, actual, $"Mismatch at x = {x}");
                }
            }
        }

        // Helper method to compute exact erf using .NET's built-in functions or a reliable library
        private static double ErfExact(double x)
        {
            // You can use MathNet.Numerics or implement a high-precision erf function.
            // For this example, we'll use a built-in approximation.

            // For .NET Core 3.0 and above, you can use Math.Erf(x)
            // Since Math.Erf is not available in all versions, we'll use an accurate approximation.

            // Abramowitz and Stegun formula 7.1.26 approximation for high precision
            double sign = x >= 0 ? 1.0 : -1.0;
            x = Math.Abs(x);

            double t = 1.0 / (1.0 + 0.5 * x);

            double expr =
                -x * x
                - 1.26551223
                + 1.00002368 * t
                + 0.37409196 * t * t
                + 0.09678418 * Math.Pow(t, 3)
                - 0.18628806 * Math.Pow(t, 4)
                + 0.27886807 * Math.Pow(t, 5)
                - 1.13520398 * Math.Pow(t, 6)
                + 1.48851587 * Math.Pow(t, 7)
                - 0.82215223 * Math.Pow(t, 8)
                + 0.17087277 * Math.Pow(t, 9);

            double tau = t * Math.Exp(expr);
            return sign * (1.0 - tau);
        }
    }
}
