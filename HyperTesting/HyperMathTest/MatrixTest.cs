//using HyperMath.src.Core;
//using System.Numerics;

//namespace HyperTesting.HyperMathTest
//{
//    [TestClass]
//    public class MatrixTest
//    {
        
//        [TestMethod]
//        public void TestMatrixAddition()
//        {
//            Matrix<double>.SetParallelizationThreshold(1000);

//            var matrixA = new Matrix<double>(2, 2);
//            var matrixB = new Matrix<double>(2, 2);
//            // Initialize matrices
//            matrixA[0, 0] = 1.0; matrixA[0, 1] = 2.0;
//            matrixA[1, 0] = 3.0; matrixA[1, 1] = 4.0;

//            matrixB[0, 0] = 5.0; matrixB[0, 1] = 6.0;
//            matrixB[1, 0] = 7.0; matrixB[1, 1] = 8.0;

//            var result = matrixA + matrixB;

//            Assert.AreEqual(6.0, result[0, 0], 0.01);
//            Assert.AreEqual(8.0, result[0, 1], 0.01);
//            Assert.AreEqual(10.0, result[1, 0], 0.01);
//            Assert.AreEqual(12.0, result[1, 1], 0.01);
//        }

//        [TestMethod]
//        public void TestMatrixAdditionParallel()
//        {
//            Matrix<double>.SetParallelizationThreshold(1);

//            var matrixA = new Matrix<double>(2, 2);
//            var matrixB = new Matrix<double>(2, 2);
//            // Initialize matrices
//            matrixA[0, 0] = 1.0; matrixA[0, 1] = 2.0;
//            matrixA[1, 0] = 3.0; matrixA[1, 1] = 4.0;

//            matrixB[0, 0] = 5.0; matrixB[0, 1] = 6.0;
//            matrixB[1, 0] = 7.0; matrixB[1, 1] = 8.0;

//            var result = matrixA + matrixB;

//            Assert.AreEqual(6.0, result[0, 0], 0.01);
//            Assert.AreEqual(8.0, result[0, 1], 0.01);
//            Assert.AreEqual(10.0, result[1, 0], 0.01);
//            Assert.AreEqual(12.0, result[1, 1], 0.01);
//        }


//        [TestMethod]
//        public void TestMatrixSubtraction()
//        {
//            Matrix<double>.SetParallelizationThreshold(1000);

//            var matrixA = new Matrix<double>(2, 2);
//            var matrixB = new Matrix<double>(2, 2);
//            // Initialize matrices
//            matrixA[0, 0] = 5.0; matrixA[0, 1] = 6.0;
//            matrixA[1, 0] = 7.0; matrixA[1, 1] = 8.0;

//            matrixB[0, 0] = 1.0; matrixB[0, 1] = 2.0;
//            matrixB[1, 0] = 3.0; matrixB[1, 1] = 4.0;

//            var result = matrixA - matrixB;

//            Assert.AreEqual(4.0, result[0, 0], 0.01);
//            Assert.AreEqual(4.0, result[0, 1], 0.01);
//            Assert.AreEqual(4.0, result[1, 0], 0.01);
//            Assert.AreEqual(4.0, result[1, 1], 0.01);
//        }

//        [TestMethod]
//        public void TestMatrixSubtractionParallel()
//        {
//            Matrix<double>.SetParallelizationThreshold(1);

//            var matrixA = new Matrix<double>(2, 2);
//            var matrixB = new Matrix<double>(2, 2);
//            // Initialize matrices
//            matrixA[0, 0] = 5.0; matrixA[0, 1] = 6.0;
//            matrixA[1, 0] = 7.0; matrixA[1, 1] = 8.0;

//            matrixB[0, 0] = 1.0; matrixB[0, 1] = 2.0;
//            matrixB[1, 0] = 3.0; matrixB[1, 1] = 4.0;

//            var result = matrixA - matrixB;

//            Assert.AreEqual(4.0, result[0, 0], 0.01);
//            Assert.AreEqual(4.0, result[0, 1], 0.01);
//            Assert.AreEqual(4.0, result[1, 0], 0.01);
//            Assert.AreEqual(4.0, result[1, 1], 0.01);
//        }


//        [TestMethod]
//        public void TestMatrixMultiplication()
//        {
//            Matrix<double>.SetParallelizationThreshold(1000);

//            var matrixA = new Matrix<double>(2, 3);
//            var matrixB = new Matrix<double>(3, 2);
//            // Initialize matrices
//            matrixA[0, 0] = 1.0; matrixA[0, 1] = 2.0; matrixA[0, 2] = 3.0;
//            matrixA[1, 0] = 4.0; matrixA[1, 1] = 5.0; matrixA[1, 2] = 6.0;

//            matrixB[0, 0] = 7.0; matrixB[0, 1] = 8.0;
//            matrixB[1, 0] = 9.0; matrixB[1, 1] = 10.0;
//            matrixB[2, 0] = 11.0; matrixB[2, 1] = 12.0;

//            var result = matrixA * matrixB;

//            Assert.AreEqual(58.0, result[0, 0], 0.01);
//            Assert.AreEqual(64.0, result[0, 1], 0.01);
//            Assert.AreEqual(139.0, result[1, 0], 0.01);
//            Assert.AreEqual(154.0, result[1, 1], 0.01);
//        }

//        [TestMethod]
//        public void TestMatrixMultiplicationParallel()
//        {
//            Matrix<double>.SetParallelizationThreshold(1);

//            var matrixA = new Matrix<double>(2, 3);
//            var matrixB = new Matrix<double>(3, 2);
//            // Initialize matrices
//            matrixA[0, 0] = 1.0; matrixA[0, 1] = 2.0; matrixA[0, 2] = 3.0;
//            matrixA[1, 0] = 4.0; matrixA[1, 1] = 5.0; matrixA[1, 2] = 6.0;

//            matrixB[0, 0] = 7.0; matrixB[0, 1] = 8.0;
//            matrixB[1, 0] = 9.0; matrixB[1, 1] = 10.0;
//            matrixB[2, 0] = 11.0; matrixB[2, 1] = 12.0;

//            var result = matrixA * matrixB;

//            Assert.AreEqual(58.0, result[0, 0], 0.01);
//            Assert.AreEqual(64.0, result[0, 1], 0.01);
//            Assert.AreEqual(139.0, result[1, 0], 0.01);
//            Assert.AreEqual(154.0, result[1, 1], 0.01);
//        }

//        [TestMethod]
//        public void TestMatrixInverse()
//        {
//            Matrix<double>.SetParallelizationThreshold(1000);

//            var matrix = new Matrix<double>(2, 2);
//            // Initialize matrix
//            matrix[0, 0] = 4.0; matrix[0, 1] = 7.0;
//            matrix[1, 0] = 2.0; matrix[1, 1] = 6.0;

//            var inverse = Matrix<double>.Inverse(matrix);

//            Assert.AreEqual(0.6, inverse[0, 0], 0.01);
//            Assert.AreEqual(-0.7, inverse[0, 1], 0.01);
//            Assert.AreEqual(-0.2, inverse[1, 0], 0.01);
//            Assert.AreEqual(0.4, inverse[1, 1], 0.01);
//        }

//        [TestMethod]
//        public void TestMatrixInverseParallel()
//        {
//            Matrix<double>.SetParallelizationThreshold(1);

//            var matrix = new Matrix<double>(2, 2);
//            // Initialize matrix
//            matrix[0, 0] = 4.0; matrix[0, 1] = 7.0;
//            matrix[1, 0] = 2.0; matrix[1, 1] = 6.0;

//            var inverse = Matrix<double>.Inverse(matrix);

//            Assert.AreEqual(0.6, inverse[0, 0], 0.01);
//            Assert.AreEqual(-0.7, inverse[0, 1], 0.01);
//            Assert.AreEqual(-0.2, inverse[1, 0], 0.01);
//            Assert.AreEqual(0.4, inverse[1, 1], 0.01);
//        }

//        [TestMethod]
//        [ExpectedException(typeof(ArgumentException))]
//        public void TestMatrixInverse_SingularMatrix()
//        {
//            Matrix<double>.SetParallelizationThreshold(1000);

//            var matrix = new Matrix<double>(2, 2);
//            // Initialize singular matrix
//            matrix[0, 0] = 1.0; matrix[0, 1] = 2.0;
//            matrix[1, 0] = 2.0; matrix[1, 1] = 4.0;

//            var inverse = Matrix<double>.Inverse(matrix); // Should throw exception
//        }

//        [TestMethod]
//        [ExpectedException(typeof(ArgumentException))]
//        public void TestMatrixInverse_SingularMatrixParallel()
//        {
//            Matrix<double>.SetParallelizationThreshold(1);

//            var matrix = new Matrix<double>(2, 2);
//            // Initialize singular matrix
//            matrix[0, 0] = 1.0; matrix[0, 1] = 2.0;
//            matrix[1, 0] = 2.0; matrix[1, 1] = 4.0;

//            var inverse = Matrix<double>.Inverse(matrix); // Should throw exception
//        }

//        [TestMethod]
//        public void TestMatrixDivision()
//        {
//            Matrix<double>.SetParallelizationThreshold(1000);

//            var matrixA = new Matrix<double>(2, 2);
//            var matrixB = new Matrix<double>(2, 2);
//            // Initialize matrices
//            matrixA[0, 0] = 4.0; matrixA[0, 1] = 8.0;
//            matrixA[1, 0] = 2.0; matrixA[1, 1] = 6.0;

//            matrixB[0, 0] = 2.0; matrixB[0, 1] = 4.0;
//            matrixB[1, 0] = 1.0; matrixB[1, 1] = 3.0;

//            var result = matrixA / matrixB;

//            // Adjust expected values based on the actual division logic
//            Assert.AreEqual(2.0, result[0, 0], 0.01); // Example expected value
//            Assert.AreEqual(0.0, result[0, 1], 0.01); // Example expected value
//            Assert.AreEqual(0.0, result[1, 0], 0.01); // Example expected value
//            Assert.AreEqual(2.0, result[1, 1], 0.01); // Example expected value
//        }

//        [TestMethod]
//        public void TestMatrixDivisionParallel()
//        {
//            Matrix<double>.SetParallelizationThreshold(1);

//            var matrixA = new Matrix<double>(2, 2);
//            var matrixB = new Matrix<double>(2, 2);
//            // Initialize matrices
//            matrixA[0, 0] = 4.0; matrixA[0, 1] = 8.0;
//            matrixA[1, 0] = 2.0; matrixA[1, 1] = 6.0;

//            matrixB[0, 0] = 2.0; matrixB[0, 1] = 4.0;
//            matrixB[1, 0] = 1.0; matrixB[1, 1] = 3.0;

//            var result = matrixA / matrixB;

//            // Adjust expected values based on the actual division logic
//            Assert.AreEqual(2.0, result[0, 0], 0.01); // Example expected value
//            Assert.AreEqual(0.0, result[0, 1], 0.01); // Example expected value
//            Assert.AreEqual(0.0, result[1, 0], 0.01); // Example expected value
//            Assert.AreEqual(2.0, result[1, 1], 0.01); // Example expected value
//        }

//        [TestMethod]
//        [ExpectedException(typeof(ArgumentException))]
//        public void TestMatrixDivision_BySingularMatrix()
//        {
//            Matrix<double>.SetParallelizationThreshold(1000);

//            var matrixA = new Matrix<double>(2, 2);
//            var matrixB = new Matrix<double>(2, 2);
//            // Initialize singular matrix
//            matrixA[0, 0] = 4.0; matrixA[0, 1] = 8.0;
//            matrixA[1, 0] = 2.0; matrixA[1, 1] = 6.0;

//            matrixB[0, 0] = 2.0; matrixB[0, 1] = 4.0;
//            matrixB[1, 0] = 2.0; matrixB[1, 1] = 4.0; // This matrix is singular

//            var result = matrixA / matrixB; // Should throw exception
//        }

//        [TestMethod]
//        [ExpectedException(typeof(ArgumentException))]
//        public void TestMatrixDivision_BySingularMatrixParallel()
//        {
//            Matrix<double>.SetParallelizationThreshold(1);

//            var matrixA = new Matrix<double>(2, 2);
//            var matrixB = new Matrix<double>(2, 2);
//            // Initialize singular matrix
//            matrixA[0, 0] = 4.0; matrixA[0, 1] = 8.0;
//            matrixA[1, 0] = 2.0; matrixA[1, 1] = 6.0;

//            matrixB[0, 0] = 2.0; matrixB[0, 1] = 4.0;
//            matrixB[1, 0] = 2.0; matrixB[1, 1] = 4.0; // This matrix is singular

//            var result = matrixA / matrixB; // Should throw exception
//        }
//    }
//}