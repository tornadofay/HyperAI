using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperMathTest.ActivationFunctions;

[TestClass]
public class ActivationNumericalGradientTest
{
    [TestMethod]
    public void CommonActivations_Backward_MatchesNumericalGradient()
    {
        var x = new Tensor<float>(new float[] { -1.2f, -0.3f, 0.2f, 0.8f, 1.5f, -2.0f }, new int[] { 2, 3 });

        AssertActivationClose(new IdentityActivation<float>(), x);
        AssertActivationClose(new ReLUActivation<float>(), x);
        AssertActivationClose(new SigmoidActivation<float>(), x);
        AssertActivationClose(new TanhActivation<float>(), x);
        AssertActivationClose(new LeakyReLUActivation<float>(0.01f), x);
        AssertActivationClose(new SoftplusActivation<float>(), x);
        AssertActivationClose(new GELUActivation<float>(), x);
        AssertActivationClose(new SwishActivation<float>(), x);
        AssertActivationClose(new ELUActivation<float>(1.0f), x);
        AssertActivationClose(new MishActivation<float>(), x);
        AssertActivationClose(new HardSigmoidActivation<float>(), x);
        AssertActivationClose(new HardTanhActivation<float>(), x);
    }

    [TestMethod]
    public void AdditionalActivations_Backward_MatchesNumericalGradient()
    {
        var x = new Tensor<float>(new float[] { -1.2f, -0.3f, 0.2f, 0.8f, 1.5f, -2.0f }, new int[] { 2, 3 });
        AssertActivationClose(new SELUActivation<float>(), x);
        AssertActivationClose(new PReLUActivation<float>(0.25f), x);
        AssertActivationClose(new ArcTanActivation<float>(), x);
    }
    [TestMethod]
    public void Softmax_Backward_MatchesNumericalGradient()
    {
        var x = new Tensor<float>(new float[] { 0.2f, -0.1f, 0.5f, 1.0f, -0.5f, 0.3f }, new int[] { 2, 3 });
        var act = new SoftmaxActivation<float>(axis: -1);
        var y = act.Forward(x);
        var gradOut = new Tensor<float>(new float[] { 0.1f, -0.2f, 0.3f, -0.4f, 0.2f, 0.1f }, new int[] { 2, 3 });
        var analytic = act.Backward(x, gradOut);

        var num = NumericalGradient(x, p =>
        {
            var yp = new SoftmaxActivation<float>(axis: -1).Forward(p);
            return Dot(yp, gradOut);
        });

        AssertTensorClose(num, analytic, 2e-2f);
    }

    private static void AssertActivationClose(IActivationFunction<float> act, Tensor<float> x, float tol = 2e-2f)
    {
        var y = act.Forward(x);
        var gradOut = OnesLike(x);
        var analytic = act.Backward(x, gradOut);
        var num = NumericalGradient(x, p => Sum(act.Forward(p)));
        AssertTensorClose(num, analytic, tol, act.GetType().Name);
    }

    private static Tensor<float> OnesLike(Tensor<float> x)
    {
        int total = x.Shape.Aggregate(1, (a, b) => a * b);
        return new Tensor<float>(Enumerable.Repeat(1f, total).ToArray(), (int[])x.Shape.Clone());
    }

    private static float Sum(Tensor<float> t)
    {
        float s = 0;
        int total = t.Shape.Aggregate(1, (a, b) => a * b);
        for (int i = 0; i < total; i++) s += GetFlat(t, i);
        return s;
    }

    private static float Dot(Tensor<float> a, Tensor<float> b)
    {
        float s = 0;
        int total = a.Shape.Aggregate(1, (x, y) => x * y);
        for (int i = 0; i < total; i++) s += GetFlat(a, i) * GetFlat(b, i);
        return s;
    }

    private static Tensor<float> NumericalGradient(Tensor<float> x, Func<Tensor<float>, float> f, float eps = 1e-3f)
    {
        var grad = new Tensor<float>((int[])x.Shape.Clone());
        int total = x.Shape.Aggregate(1, (a, b) => a * b);
        for (int i = 0; i < total; i++)
        {
            var plus = CloneWithEpsilon(x, i, eps);
            var minus = CloneWithEpsilon(x, i, -eps);
            SetFlat(grad, i, (f(plus) - f(minus)) / (2f * eps));
        }
        return grad;
    }

    private static Tensor<float> CloneWithEpsilon(Tensor<float> src, int flatIndex, float eps)
    {
        int total = src.Shape.Aggregate(1, (a, b) => a * b);
        var data = new float[total];
        for (int i = 0; i < total; i++) data[i] = GetFlat(src, i);
        data[flatIndex] += eps;
        return new Tensor<float>(data, (int[])src.Shape.Clone());
    }

    private static float GetFlat(Tensor<float> t, int flat)
    {
        var idx = Unflatten(flat, t.Shape);
        return t[idx];
    }

    private static void SetFlat(Tensor<float> t, int flat, float value)
    {
        var idx = Unflatten(flat, t.Shape);
        t[idx] = value;
    }

    private static int[] Unflatten(int flat, int[] shape)
    {
        var idx = new int[shape.Length];
        int rem = flat;
        for (int d = shape.Length - 1; d >= 0; d--)
        {
            idx[d] = rem % shape[d];
            rem /= shape[d];
        }
        return idx;
    }

    private static void AssertTensorClose(Tensor<float> expected, Tensor<float> actual, float tol, string name = "")
    {
        int total = expected.Shape.Aggregate(1, (a, b) => a * b);
        for (int i = 0; i < total; i++)
        {
            float e = GetFlat(expected, i);
            float a = GetFlat(actual, i);
            Assert.IsTrue(MathF.Abs(e - a) <= tol, $"{name} mismatch at {i}: expected {e}, actual {a}");
        }
    }
}



