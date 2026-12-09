using HyperMath.src.Core.Tensor;

namespace HyperMathUnitTest
{
    [TestClass]
    public class TensorSmokeTests
    {
        [TestMethod]
        public void Tensor_AddAndMultiply_Work()
        {
            var a = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new[] { 2, 2 });
            var b = new Tensor<float>(new float[] { 10, 20, 30, 40 }, new[] { 2, 2 });

            var sum = a.Add(b);
            var prod = a.MultiplyScalar(2f);

            CollectionAssert.AreEqual(new float[] { 11, 22, 33, 44 }, sum.ToArray());
            CollectionAssert.AreEqual(new float[] { 2, 4, 6, 8 }, prod.ToArray());
        }

        [TestMethod]
        public void Tensor_MatMul_Works()
        {
            var a = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new[] { 2, 3 });
            var b = new Tensor<float>(new float[] { 7, 8, 9, 10, 11, 12 }, new[] { 3, 2 });

            var c = a.MatMul(b);

            CollectionAssert.AreEqual(new[] { 2, 2 }, c.Shape);
            CollectionAssert.AreEqual(new float[] { 58, 64, 139, 154 }, c.ToArray());
        }
    }
}
