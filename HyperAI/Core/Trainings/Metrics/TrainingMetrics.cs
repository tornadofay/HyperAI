using System.Numerics;
using System.Text;
using System.Threading;

namespace HyperAI.Core.Trainings.Metrics
{
    public class TrainingMetrics<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        //private int _batchCount = 0;
        //private T _m2 = T.Zero; // For incremental variance calculation
        //public int Epoch { get; set; }
        //public T AverageError { get; private set; } = T.Zero;
        //public T MinError { get; private set; } = T.Zero;
        //public T MaxError { get; private set; } = T.Zero;
        //public T StandardDeviation { get; private set; } = T.Zero;
        //public T Variance { get; private set; } = T.Zero;
        //public T SumError { get; private set; } = T.Zero;
        //public T Range { get; private set; } = T.Zero;
        //public T MedianError { get; private set; } = T.Zero;
        //public T ModeError { get; private set; } = T.Zero;
        //public T MeanAbsoluteDeviation { get; private set; } = T.Zero;
        //public T Skewness { get; private set; } = T.Zero;
        //public T Kurtosis { get; private set; } = T.Zero;
        //public T Percentile25 { get; private set; } = T.Zero;
        //public T Percentile75 { get; private set; } = T.Zero;
        //public T InterquartileRange { get; private set; } = T.Zero;
        //public TimeSpan EpochDuration { get; set; }


        private int _batchCount = 0;
        private T _batchMean = T.Zero;
        private T _m2 = T.Zero; // Sum of squares of differences from the current mean
        private T _m3 = T.Zero; // Sum for skewness calculation
        private T _m4 = T.Zero; // Sum for kurtosis calculation

        // Constants of type T
        private static readonly T One = T.One;
        private static readonly T Two = T.CreateChecked(2);
        private static readonly T Three = T.CreateChecked(3);
        private static readonly T Four = T.CreateChecked(4);
        private static readonly T Six = T.CreateChecked(6);

        // List to store errors for metrics that require all data points
        private readonly List<T> _batchErrors = new();

        /// <summary>
        /// When false, skips storing per-batch error values (reduces memory). Median/mode/percentiles/MAD will be unavailable.
        /// </summary>
        public bool CollectBatchErrors { get; set; } = true;

        public int Epoch { get; set; }

        // Basic statistical properties
        public T AverageError { get; private set; } = T.Zero;
        public T MinError { get; private set; } = T.Zero;
        public T MaxError { get; private set; } = T.Zero;
        public T Range => MaxError - MinError;
        public T SumError { get; private set; } = T.Zero;

        // Variance and Standard Deviation
        public T Variance { get; private set; } = T.Zero;
        public T StandardDeviation { get; private set; } = T.Zero;

        // Additional metrics
        public T MedianError { get; private set; } = T.Zero;
        public T ModeError { get; private set; } = T.Zero;
        public T MeanAbsoluteDeviation { get; private set; } = T.Zero;
        public T Skewness { get; private set; } = T.Zero;
        public T Kurtosis { get; private set; } = T.Zero;
        public T Percentile25 { get; private set; } = T.Zero;
        public T Percentile75 { get; private set; } = T.Zero;
        public T InterquartileRange => Percentile75 - Percentile25;

        public TimeSpan EpochDuration { get; set; }


        public void AddBatchError(T error)
        {
            _batchCount++;
            if (CollectBatchErrors)
                _batchErrors.Add(error);

            // Update sum for mean calculation
            SumError += error;

            // Update Min and Max
            if (_batchCount == 1)
            {
                MinError = error;
                MaxError = error;
            }
            else
            {
                if (error.CompareTo(MinError) < 0) MinError = error;
                if (error.CompareTo(MaxError) > 0) MaxError = error;
            }

            // Update mean and higher-order moments using Welford's algorithm
            T delta = error - _batchMean;
            T deltaN = delta / T.CreateChecked(_batchCount);
            T deltaN2 = deltaN * deltaN;
            T term1 = delta * deltaN * T.CreateChecked(_batchCount - 1);

            _batchMean += deltaN;
            _m4 += term1 * deltaN2 * (T.CreateChecked(_batchCount * _batchCount - 3 * _batchCount + 3))
                   + Six * deltaN2 * _m2
                   - Four * deltaN * _m3;
            _m3 += term1 * deltaN * (T.CreateChecked(_batchCount - 2)) - Three * deltaN * _m2;
            _m2 += term1;

            // Update statistical properties
            AverageError = _batchMean;
            if (_batchCount > 1)
            {
                T n = T.CreateChecked(_batchCount);
                Variance = _m2 / (n - One);
                StandardDeviation = T.Sqrt(Variance);

                // Skewness requires n >= 3 and non-zero standard deviation.
                if (_batchCount > 2 && !StandardDeviation.Equals(T.Zero))
                {
                    Skewness = (n * T.Sqrt(n - One) * _m3) /
                               ((n - One) * (n - Two) * T.Pow(StandardDeviation, Three));
                }
                else
                {
                    Skewness = T.Zero;
                }

                // Kurtosis (excess) requires n >= 4 and non-zero variance.
                if (_batchCount > 3 && !Variance.Equals(T.Zero))
                {
                    Kurtosis = ((n * (n + One) * (n - One) * _m4) /
                                ((n - One) * (n - Two) * (n - Three) * T.Pow(Variance, Two)))
                               - (Three * T.Pow(n - One, Two)) /
                                 ((n - Two) * (n - Three));
                }
                else
                {
                    Kurtosis = T.Zero;
                }
            }
        }

        //public string GetEpochSummary()
        //{
        //    StringBuilder stm = new StringBuilder();

        //    stm.Append($"Epoch: {Epoch + 1} Completed with AverageError: {AverageError}, MinError: {MinError}, MaxError: {MaxError}, StandardDeviation: {StandardDeviation}, Variance: {Variance}, SumError: {SumError}, EpochDuration: {EpochDuration}.");

        //    return stm.ToString();
        //}

        //public void AddBatchError(T error)
        //{
        //    _batchCount++;

        //    // Update sum
        //    SumError += error;

        //    // Initialize MinError and MaxError on the first error
        //    if (_batchCount == 1)
        //    {
        //        MinError = error;
        //        MaxError = error;
        //    }
        //    else
        //    {
        //        // Update min and max
        //        if (error.CompareTo(MinError) < 0)
        //            MinError = error;

        //        if (error.CompareTo(MaxError) > 0)
        //            MaxError = error;
        //    }

        //    // Update mean and variance incrementally using Welford's algorithm
        //    var delta = error - AverageError;
        //    AverageError += delta / T.CreateTruncating(_batchCount);
        //    var delta2 = error - AverageError;
        //    _m2 += delta * delta2;

        //    Variance = _m2 / T.CreateChecked(_batchCount);
        //    StandardDeviation = T.Sqrt(Variance);

        //    //    // Calculate Variance and Standard Deviation
        //    //    T varianceSum = T.Zero;
        //    //    foreach (var error in _batchErrors)
        //    //    {
        //    //        var diff = error - AverageError;
        //    //        varianceSum += diff * diff;
        //    //    }
        //    //    Variance = varianceSum / T.CreateChecked(_batchErrors.Count);
        //    //    StandardDeviation = T.Sqrt(Variance);

        //    //    // Additional metrics like Median, Mode, etc., can be calculated similarly
        //    //    // For brevity, they are not fully implemented here
        //}

        public void Clear()
        {
            _batchCount = 0;
            _batchMean = T.Zero;
            _m2 = T.Zero;
            _m3 = T.Zero;
            _m4 = T.Zero;
            _batchErrors.Clear();

            AverageError = T.Zero;
            MinError = T.Zero;
            MaxError = T.Zero;
            SumError = T.Zero;
            Variance = T.Zero;
            StandardDeviation = T.Zero;
            MedianError = T.Zero;
            ModeError = T.Zero;
            MeanAbsoluteDeviation = T.Zero;
            Skewness = T.Zero;
            Kurtosis = T.Zero;
            Percentile25 = T.Zero;
            Percentile75 = T.Zero;
        }

        /// <summary>
        /// Calculates metrics that require all data points. Should be called after all batch errors have been added.
        /// </summary>
        public void CalculateFinalMetrics()
        {
            if (_batchCount == 0) return;
            if (!CollectBatchErrors || _batchErrors.Count == 0) return;

            // Sort the list for percentile and median calculations
            _batchErrors.Sort();

            // Median
            int middleIndex = _batchCount / 2;
            if (_batchCount % 2 == 0)
            {
                MedianError = (_batchErrors[middleIndex - 1] + _batchErrors[middleIndex]) / T.CreateChecked(2);
            }
            else
            {
                MedianError = _batchErrors[middleIndex];
            }

            // Mode
            ModeError = CalculateMode();

            // Percentiles
            Percentile25 = CalculatePercentile(25);
            Percentile75 = CalculatePercentile(75);

            // Mean Absolute Deviation
            T madSum = T.Zero;
            foreach (var error in _batchErrors)
            {
                madSum += T.Abs(error - AverageError);
            }
            MeanAbsoluteDeviation = madSum / T.CreateChecked(_batchCount);
        }


        #region Helper Methods

        // Helper method to calculate the mode
        private T CalculateMode()
        {
            if (_batchErrors.Count == 0) return T.Zero;

            Dictionary<T, int> frequency = new();
            foreach (var error in _batchErrors)
            {
                if (frequency.ContainsKey(error))
                {
                    frequency[error]++;
                }
                else
                {
                    frequency[error] = 1;
                }
            }

            int maxCount = 0;
            T mode = default;
            foreach (var pair in frequency)
            {
                if (pair.Value > maxCount)
                {
                    maxCount = pair.Value;
                    mode = pair.Key;
                }
            }

            return mode;
        }

        // Helper method to calculate percentiles
        private T CalculatePercentile(int percentile)
        {
            if (_batchErrors.Count == 0) return T.Zero;

            double position = (percentile / 100.0) * (_batchErrors.Count - 1);
            int lowerIndex = (int)Math.Floor(position);
            int upperIndex = (int)Math.Ceiling(position);

            if (lowerIndex == upperIndex)
            {
                return _batchErrors[lowerIndex];
            }
            else
            {
                T lowerValue = _batchErrors[lowerIndex];
                T upperValue = _batchErrors[upperIndex];
                T fraction = T.CreateChecked(position - lowerIndex);
                return lowerValue + fraction * (upperValue - lowerValue);
            }
        }

        #endregion

        #region Summary

        /// <summary>
        /// Provides a summary of the epoch metrics that are helpful for debugging.
        /// Should be called after adding all batch errors but before CalculateFinalMetrics.
        /// </summary>
        public string GetEpochSummary()
        {
            StringBuilder stm = new StringBuilder();

            stm.Append($"Epoch: {Epoch} Completed, ");
            stm.Append($"Total Batches: {_batchCount}, ");
            stm.Append($"Average Error: {AverageError:F4}, ");
            stm.Append($"Min Error: {MinError:F4}, ");
            stm.Append($"Max Error: {MaxError:F4} , ");
            stm.Append($"Range: {Range:F4} , ");
            stm.Append($"Standard Deviation: {StandardDeviation:F4}, ");
            stm.Append($"Variance: {Variance:F4}, ");
            if (!StandardDeviation.Equals(T.Zero))
            {
                stm.Append($"Skewness: {Skewness:F4}, ");
                stm.Append($"Kurtosis: {Kurtosis:F4}, ");
            }
            else
            {
                stm.Append("Skewness: N/A (Standard Deviation is zero), ");
                stm.Append("Kurtosis: N/A (Standard Deviation is zero), ");
            }
            stm.Append($"Sum Error: {SumError:F4}, ");
            stm.AppendLine($"Epoch Duration: {EpochDuration}.");

            return stm.ToString();
        }

        /// <summary>
        /// Provides a final summary of all metrics after CalculateFinalMetrics has been called.
        /// Includes metrics that require all data points like median, mode, percentiles, and mean absolute deviation.
        /// </summary>
        public string GetFinalSummary()
        {
            StringBuilder stm = new StringBuilder();

            stm.Append($"Epoch: {Epoch} Final Metrics, ");
            stm.Append($"Total Batches: {_batchCount}, ");
            stm.Append($"Average Error: {AverageError:F4}, ");
            stm.Append($"Median Error: {MedianError:F4}, ");
            stm.Append($"Mode Error: {ModeError:F4}, ");
            stm.Append($"Min Error: {MinError:F4}, ");
            stm.Append($"Max Error: {MaxError:F4}, ");
            stm.Append($"Range: {Range:F4}, ");
            stm.Append($"Standard Deviation: {StandardDeviation:F4}, ");
            stm.Append($"Variance: {Variance:F4}, ");
            stm.Append($"Mean Absolute Deviation: {MeanAbsoluteDeviation:F4}, ");
            if (!StandardDeviation.Equals(T.Zero))
            {
                stm.Append($"Skewness: {Skewness:F4}, ");
                stm.Append($"Kurtosis: {Kurtosis:F4}, ");
            }
            else
            {
                stm.Append("Skewness: N/A (Standard Deviation is zero), ");
                stm.Append("Kurtosis: N/A (Standard Deviation is zero), ");
            }
            stm.Append($"25th Percentile: {Percentile25:F4}, ");
            stm.Append($"75th Percentile: {Percentile75:F4}, ");
            stm.Append($"Interquartile Range: {InterquartileRange:F4}, ");
            stm.Append($"Sum Error: {SumError:F4}, ");
            stm.Append($"Epoch Duration: {EpochDuration}.");

            return stm.ToString();
        }

        #endregion



        //private readonly List<T> _batchErrors = new List<T>();
        //public IReadOnlyList<T> BatchErrors => _batchErrors.AsReadOnly();



        ///// <summary>
        ///// Calculates statistical metrics based on the batch errors.
        ///// </summary>
        //public void CalculateStatistics()
        //{
        //    if (_batchErrors.Count == 0)
        //    {
        //        AverageError = T.Zero;
        //        MinError = T.Zero;
        //        MaxError = T.Zero;
        //        Variance = T.Zero;
        //        SumError = T.Zero;
        //        // Initialize other metrics as needed
        //        return;
        //    }

        //    SumError = _batchErrors.Aggregate(T.Zero, (acc, val) => acc + val);
        //    AverageError = SumError / T.CreateChecked(_batchErrors.Count);
        //    MinError = _batchErrors.Min();
        //    MaxError = _batchErrors.Max();

        //    // Calculate Variance and Standard Deviation
        //    T varianceSum = T.Zero;
        //    foreach (var error in _batchErrors)
        //    {
        //        var diff = error - AverageError;
        //        varianceSum += diff * diff;
        //    }
        //    Variance = varianceSum / T.CreateChecked(_batchErrors.Count);
        //    StandardDeviation = T.Sqrt(Variance);

        //    // Additional metrics like Median, Mode, etc., can be calculated similarly
        //    // For brevity, they are not fully implemented here
        //}

        ///// <summary>
        ///// Clears all batch errors.
        ///// </summary>
        //public void ClearBatchErrors()
        //{
        //    _batchErrors.Clear();
        //}
    }
}
