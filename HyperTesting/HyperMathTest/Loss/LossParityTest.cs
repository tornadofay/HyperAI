using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperMathTest.Loss;

[TestClass]
public class LossParityTest
{
    [TestMethod]
    public void CrossEntropy_Matches_CategoricalCrossEntropy_ForSameInputs()
    {
        var pred = new Tensor<float>(new float[] { 2.0f, 0.5f, -1.0f, 0.1f, 0.2f, 0.3f }, new int[] { 2, 3 });
        var target = new Tensor<float>(new float[] { 1f, 0f, 0f, 0f, 0f, 1f }, new int[] { 2, 3 });

        var ce = new CrossEntropyLoss<float>(axis: -1);
        var cce = new CategoricalCrossEntropyLoss<float>(axis: -1);

        float ceLoss = ce.ComputeLoss(pred.CloneAsTensor(), target.CloneAsTensor(), fromLogits: true);
        float cceLoss = cce.ComputeLoss(pred.CloneAsTensor(), target.CloneAsTensor(), fromLogits: true);
        Assert.AreEqual(cceLoss, ceLoss, 1e-5f);

        var ceGrad = ce.ComputeGradient(pred.CloneAsTensor(), target.CloneAsTensor(), fromLogits: true);
        var cceGrad = cce.ComputeGradient(pred.CloneAsTensor(), target.CloneAsTensor(), fromLogits: true);
        for (int r = 0; r < 2; r++)
            for (int c = 0; c < 3; c++)
                Assert.AreEqual(cceGrad[r, c], ceGrad[r, c], 1e-5f);
    }
}
