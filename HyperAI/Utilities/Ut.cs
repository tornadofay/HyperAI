using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace HyperAI.Utilities
{
    public static class Ut
    {
        private static readonly ThreadLocal<Random> _random =
            new ThreadLocal<Random>(() => new Random(Interlocked.Increment(ref _seed)));

        private static int _seed = Environment.TickCount;

        public static Random GetRandomNumber => _random.Value;

        public static float Truncate(float value, int digits)
        {
            if (digits < 0) throw new ArgumentException("Digits must be non-negative.", nameof(digits));
            double mult = Math.Pow(10.0, digits);
            return (float)(Math.Truncate(mult * value) / mult);
        }

        public static float NextFloat(float min = -1f, float max = 1f)
        {
            if (min > max) throw new ArgumentException("Min must be less than or equal to max.");
            return (float)(GetRandomNumber.NextDouble() * (max - min) + min);
        }

        public static float[] ConvertStringToFloatArray(string txt)
        {
            if (string.IsNullOrWhiteSpace(txt)) throw new ArgumentException("Input string cannot be null or whitespace.", nameof(txt));
            var parts = txt.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
            var result = new float[parts.Length];
            for (int i = 0; i < parts.Length; i++)
            {
                result[i] = float.Parse(parts[i], CultureInfo.InvariantCulture);
            }
            return result;
        }

        public static string ConvertFloatArrayToString(float[] arr, int decimalPlaces = 6)
        {
            if (arr == null) throw new ArgumentNullException(nameof(arr));
            if (decimalPlaces < 0) throw new ArgumentException("Decimal places must be non-negative.", nameof(decimalPlaces));
            var format = $"F{decimalPlaces}";
            var sb = new StringBuilder();
            for (int i = 0; i < arr.Length; i++)
            {
                if (i > 0) sb.Append(' ');
                sb.Append(arr[i].ToString(format, CultureInfo.InvariantCulture));
            }
            return sb.ToString();
        }

        public static float HeInitialization(int fanIn)
        {
            return (float)(NextFloat() * Math.Sqrt(2.0 / fanIn));
        }

        public static float XavierInitialization(int fanIn, int fanOut)
        {
            return (float)(NextFloat() * Math.Sqrt(6.0 / (fanIn + fanOut)));
        }
    }
}
