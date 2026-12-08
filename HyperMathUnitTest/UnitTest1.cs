using HyperMath.src.Core;
using System;

namespace HyperMathUnitTest
{
    [TestClass]
    public class UnitTest1
    {
        [TestMethod]
        public void TestMethod1()
        {
            // Creating vectors of built-in types
            Vector<float> floatVector = new Vector<float>(new float[] { 3.0f, 4.0f });
            Vector<double> doubleVector = new Vector<double>(new double[] { 3.0, 4.0 });
            Vector<decimal> decimalVector = new Vector<decimal>(new decimal[] { 3.0m, 4.0m });

            // Calculating magnitudes
            float floatMag = floatVector.Magnitude();
            double doubleMag = doubleVector.Magnitude();
            decimal decimalMag = decimalVector.Magnitude();

            Matrix<float> floatmatrix = new Matrix<float>(10, 10);

        }
    }
}