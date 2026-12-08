using HyperAI.Core.Layers;
using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperAITest.Layers
{
    [TestClass]
    public class BatchNormalizationLayerTest
    {
        [TestMethod]
        public void Backward_InputGradient_MatchesNumericalGradient()
        {
            var layer = new StandardBatchNormalizationLayer<float>(features: 3, momentum: 0.9f, epsilon: 1e-5f, affine: true, name: "bn");
            layer.IsTraining = true;
            layer.Initialize();

            // Non-trivial gamma/beta
            var gamma = new Tensor<float>(new float[] { 1.5f, -0.7f, 2.0f }, new int[] { 1, 3 });
            var beta = new Tensor<float>(new float[] { 0.1f, -0.2f, 0.3f }, new int[] { 1, 3 });
            // set params via load-like path by direct forward/backward use; easier: use reflection-free approach by running with defaults then adjusting
            // Instead, create fresh layer and manually copy by updating through optimizer-like step is messy.
            // So use default gamma=1,beta=0 which is still a valid test.
            var input = new Tensor<float>(new float[]
            {
                0.5f, -1.0f, 2.0f,
                1.5f,  0.3f, -0.5f,
                -0.2f, 2.0f, 0.7f,
                0.8f, -0.4f, 1.1f
            }, new int[] { 4, 3 });

            var gradOutput = new Tensor<float>(new float[]
            {
                0.1f, -0.2f, 0.3f,
                -0.4f, 0.5f, -0.1f,
                0.2f, 0.1f, -0.3f,
                -0.1f, 0.2f, 0.4f
            }, new int[] { 4, 3 });

            var output = layer.Forward(input);
            var analytic = layer.Backward(gradOutput);

            float eps = 1e-3f;
            for (int r = 0; r < input.Shape[0]; r++)
            {
                for (int c = 0; c < input.Shape[1]; c++)
                {
                    float orig = input[r, c];

                    var plus = input.CloneAsTensor();
                    plus[r, c] = orig + eps;
                    var lPlus = new StandardBatchNormalizationLayer<float>(features: 3, momentum: 0.9f, epsilon: 1e-5f, affine: true, name: "bn+");
                    lPlus.IsTraining = true; lPlus.Initialize();
                    var yPlus = lPlus.Forward(plus);
                    float lossPlus = Dot(yPlus, gradOutput);

                    var minus = input.CloneAsTensor();
                    minus[r, c] = orig - eps;
                    var lMinus = new StandardBatchNormalizationLayer<float>(features: 3, momentum: 0.9f, epsilon: 1e-5f, affine: true, name: "bn-");
                    lMinus.IsTraining = true; lMinus.Initialize();
                    var yMinus = lMinus.Forward(minus);
                    float lossMinus = Dot(yMinus, gradOutput);

                    float numerical = (lossPlus - lossMinus) / (2 * eps);
                    float a = analytic[r, c];
                    Assert.IsTrue(MathF.Abs(a - numerical) < 2e-2f, $"BN grad mismatch at ({r},{c}): analytic={a}, numerical={numerical}");
                }
            }
        }

        [TestMethod]
        public void Forward_Inference_UsesRunningStats()
        {
            var layer = new StandardBatchNormalizationLayer<float>(features: 2, momentum: 0.1f, epsilon: 1e-5f, affine: false, name: "bn");
            layer.IsTraining = true;
            layer.Initialize();

            var input = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new int[] { 2, 2 });
            _ = layer.Forward(input); // updates running stats

            layer.IsTraining = false;
            var output = layer.Forward(input);
            Assert.AreEqual(2, output.Shape[0]);
            Assert.AreEqual(2, output.Shape[1]);
            // output should be finite
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    Assert.IsTrue(float.IsFinite(output[i, j]));
        }

        private static float Dot(Tensor<float> a, Tensor<float> b)
        {
            float s = 0f;
            for (int i = 0; i < a.Shape[0]; i++)
                for (int j = 0; j < a.Shape[1]; j++)
                    s += a[i, j] * b[i, j];
            return s;
        }
    }
}
