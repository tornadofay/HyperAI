using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperMathTest.Tensor
{
    [TestClass]
    public class TensorHelperTest
    {
        [TestMethod]
        public void FromArray_1DArray_CreatesCorrectTensor()
        {
            // Arrange
            double[] data = new double[] { 1.0, 2.0, 3.0 };

            // Act
            var tensor = Tensor<double>.FromArray(data);

            // Assert
            Assert.AreEqual(1, tensor.Rank);
            CollectionAssert.AreEqual(new int[] { 3 }, tensor.Shape);
            CollectionAssert.AreEqual(data, tensor.ToArray());
        }

        [TestMethod]
        public void FromArray_2DArray_CreatesCorrectTensor()
        {
            // Arrange
            double[,] data = new double[,]
            {
                { 1.0, 2.0 },
                { 3.0, 4.0 }
            };

            // Act
            var tensor = Tensor<double>.FromArray(data);

            // Assert
            Assert.AreEqual(2, tensor.Rank);
            CollectionAssert.AreEqual(new int[] { 2, 2 }, tensor.Shape);
            CollectionAssert.AreEqual(new double[] { 1.0, 2.0, 3.0, 4.0 }, tensor.ToArray());
        }

        [TestMethod]
        public void FromArray_3DArray_CreatesCorrectTensor()
        {
            // Arrange
            double[,,] data = new double[,,]
            {
                {
                    { 1.0, 2.0 },
                    { 3.0, 4.0 }
                },
                {
                    { 5.0, 6.0 },
                    { 7.0, 8.0 }
                }
            };

            // Act
            var tensor = Tensor<double>.FromArray(data);

            // Assert
            Assert.AreEqual(3, tensor.Rank);
            CollectionAssert.AreEqual(new int[] { 2, 2, 2 }, tensor.Shape);
            CollectionAssert.AreEqual(new double[] { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 }, tensor.ToArray());
        }

        [TestMethod]
        public void FromArray_NullArray_ThrowsArgumentNullException()
        {
            // Arrange
            double[] data = null;

            // Act & Assert
            Assert.ThrowsException<ArgumentNullException>(() => Tensor<double>.FromArray(data));
        }

        [TestMethod]
        public void FromArray_EmptyArray_CreatesEmptyTensor()
        {
            // Arrange
            double[] data = new double[0];

            // Act
            var tensor = Tensor<double>.FromArray(data);

            // Assert
            Assert.AreEqual(1, tensor.Rank);
            CollectionAssert.AreEqual(new int[] { 0 }, tensor.Shape);
            CollectionAssert.AreEqual(data, tensor.ToArray());
        }
    }
}
