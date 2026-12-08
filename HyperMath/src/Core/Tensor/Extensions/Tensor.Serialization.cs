using System.Numerics;
using System.Text;
using System.Text.Json;

namespace HyperMath.src.Core.Tensor
{
    public partial class Tensor<T> : ICloneable, IEquatable<Tensor<T>>, IEnumerable<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {

        public string Display()
        {
            //EnsureNotDisposed();
            StringBuilder display = new StringBuilder();

            if (shape.Length == 1)
            {
                display.Append("[");
                for (int i = 0; i < shape[0]; i++)
                {
                    display.Append(this[i]);
                    if (i < shape[0] - 1)
                        display.Append(", ");
                }
                display.AppendLine("]");
            }
            else if (shape.Length == 2)
            {
                for (int i = 0; i < shape[0]; i++)
                {
                    display.Append("[");
                    for (int j = 0; j < shape[1]; j++)
                    {
                        display.Append(this[i, j]);
                        if (j < shape[1] - 1)
                            display.Append(", ");
                    }
                    display.AppendLine("]");
                }
            }
            else
            {
                display.AppendLine("Tensor data display is only implemented for 1D and 2D tensors.");
            }

            return display.ToString();
        }

        public void ToJson(Stream stream)
        {
            //EnsureNotDisposed();
            using var writer = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = false });
            writer.WriteStartObject();

            writer.WritePropertyName("shape");
            writer.WriteStartArray();
            foreach (var dim in shape)
            {
                writer.WriteNumberValue(dim);
            }
            writer.WriteEndArray();

            writer.WritePropertyName("data");
            writer.WriteStartArray();
            Span<T> span = storage.Span;
            for (int i = 0; i < totalSize; i++)
            {
                if (typeof(T) == typeof(float))
                    writer.WriteNumberValue(Convert.ToSingle(span[i]));
                else if (typeof(T) == typeof(double))
                    writer.WriteNumberValue(Convert.ToDouble(span[i]));
                else if (typeof(T) == typeof(int))
                    writer.WriteNumberValue(Convert.ToInt32(span[i]));
                else if (typeof(T) == typeof(long))
                    writer.WriteNumberValue(Convert.ToInt64(span[i]));
                else
                    throw new InvalidOperationException($"Unsupported type {typeof(T)}");
            }
            writer.WriteEndArray();

            writer.WriteEndObject();
        }

        public static Tensor<T> FromJson(Stream stream)
        {
            using var jsonDoc = JsonDocument.Parse(stream);
            var root = jsonDoc.RootElement;

            var shapeElement = root.GetProperty("shape");
            int[] shape = shapeElement.EnumerateArray().Select(x => x.GetInt32()).ToArray();

            var tensor = new Tensor<T>(shape);

            var dataElement = root.GetProperty("data");
            int index = 0;
            Span<T> span = tensor.storage.Span;

            foreach (var item in dataElement.EnumerateArray())
            {
                if (typeof(T) == typeof(float))
                    span[index++] = (T)(object)item.GetSingle();
                else if (typeof(T) == typeof(double))
                    span[index++] = (T)(object)item.GetDouble();
                else if (typeof(T) == typeof(int))
                    span[index++] = (T)(object)item.GetInt32();
                else if (typeof(T) == typeof(long))
                    span[index++] = (T)(object)item.GetInt64();
                else
                    throw new InvalidOperationException($"Unsupported type {typeof(T)}");
            }

            return tensor;
        }

        public void ToBinary(Stream stream)
        {
            //EnsureNotDisposed();
            using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
            writer.Write(shape.Length);
            foreach (var dim in shape)
            {
                writer.Write(dim);
            }
            Span<T> span = storage.Span;
            for (int i = 0; i < totalSize; i++)
            {
                if (typeof(T) == typeof(float))
                    writer.Write(Convert.ToSingle(span[i]));
                else if (typeof(T) == typeof(double))
                    writer.Write(Convert.ToDouble(span[i]));
                else if (typeof(T) == typeof(int))
                    writer.Write(Convert.ToInt32(span[i]));
                else if (typeof(T) == typeof(long))
                    writer.Write(Convert.ToInt64(span[i]));
                else
                    throw new InvalidOperationException($"Unsupported type {typeof(T)}");
            }
        }

        public static Tensor<T> FromBinary(Stream stream)
        {
            using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
            int dimensions = reader.ReadInt32();
            int[] shape = new int[dimensions];
            for (int i = 0; i < dimensions; i++)
            {
                shape[i] = reader.ReadInt32();
            }
            var tensor = new Tensor<T>(shape);
            Span<T> span = tensor.storage.Span;
            for (int i = 0; i < tensor.totalSize; i++)
            {
                if (typeof(T) == typeof(float))
                    span[i] = (T)(object)reader.ReadSingle();
                else if (typeof(T) == typeof(double))
                    span[i] = (T)(object)reader.ReadDouble();
                else if (typeof(T) == typeof(int))
                    span[i] = (T)(object)reader.ReadInt32();
                else if (typeof(T) == typeof(long))
                    span[i] = (T)(object)reader.ReadInt64();
                else
                    throw new InvalidOperationException($"Unsupported type {typeof(T)}");
            }
            return tensor;
        }
    }
}
