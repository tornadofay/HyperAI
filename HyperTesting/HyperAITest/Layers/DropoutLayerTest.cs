using HyperAI.Core.Layers;
using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperAITest.Layers
{
    [TestClass]
    public class DropoutLayerTest
    {
        [TestMethod]
        public void Forward_Inference_IsIdentity()
        {
            var layer = new DropoutLayer<float>(0.5, "d", null, seed: 123);
            layer.Initialize();
            layer.SetTraining(false);
            var input = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new int[] { 2, 2 });
            var output = layer.Forward(input);
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    Assert.AreEqual(input[i, j], output[i, j], 1e-6f);
        }

        [TestMethod]
        public void Forward_Training_ScalesAndMasks()
        {
            var layer = new DropoutLayer<float>(0.5, "d", null, seed: 123);
            layer.Initialize();
            layer.SetTraining(true);
            var input = new Tensor<float>(new float[] { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }, new int[] { 10, 1 });
            var output = layer.Forward(input);
            int zeros = 0; int scaled = 0;
            for (int i = 0; i < 10; i++)
            {
                float v = output[i, 0];
                if (MathF.Abs(v) < 1e-6f) zeros++;
                else if (MathF.Abs(v - 2.0f) < 1e-5f) scaled++;
            }
            Assert.IsTrue(zeros > 0, "expected some dropped units");
            Assert.IsTrue(scaled > 0, "expected some kept units");
            Assert.AreEqual(10, zeros + scaled, "outputs should be only 0 or scale");
        }

        [TestMethod]
        public void Backward_Inference_IsIdentity()
        {
            var layer = new DropoutLayer<float>(0.5, "d", null, seed: 123);
            layer.Initialize();
            layer.SetTraining(false);
            var grad = new Tensor<float>(new float[] { 1, -2, 3, -4 }, new int[] { 2, 2 });
            var outGrad = layer.Backward(grad);
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    Assert.AreEqual(grad[i, j], outGrad[i, j], 1e-6f);
        }
    }
}
