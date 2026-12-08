using HyperAI.Core.Data.Datasets;
using HyperAI.Core.NeuralNetworks;
using HyperAI.Core.NeuralNetworks.Factory;
using HyperAI.Core.Trainings.Evaluators;
using HyperAI.Core.Trainings.Trainers;
using HyperAI.Visualizations;
using HyperAI_UI.Logging;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using System.Text;

namespace HyperAI_UI
{
    public class TrainingStudioForm : Form
    {
        private readonly UiLogSink _logSink = new();
        private CancellationTokenSource? _cts;
        private System.Windows.Forms.Timer _logTimer;

        // Layout
        private SplitContainer _split = null!;
        private TabControl _rightTabs = null!;
        private TextBox _txtInfo = null!;
        private TextBox _txtDebug = null!;
        private TextBox _txtTrace = null!;
        private TextBox _txtErrors = null!;
        private TextBox _txtResult = null!;
        private TextBox _txtProgress = null!;
        private ProgressBar _prgEpoch = null!;
        private ProgressBar _prgBatch = null!;
        private Label _lblStatus = null!;

        // Dataset
        private ComboBox _cmbDataset = null!;
        private NumericUpDown _numXorEpochs = null!;
        private NumericUpDown _numSpiralSamples = null!;
        private NumericUpDown _numSpiralClasses = null!;
        private NumericUpDown _numSpiralSeed = null!;
        private TextBox _txtCustomPath = null!;

        // Training
        private NumericUpDown _numLearningRate = null!;
        private NumericUpDown _numEpochs = null!;
        private NumericUpDown _numBatchSize = null!;
        private ComboBox _cmbOptimizer = null!;
        private ComboBox _cmbLoss = null!;
        private CheckBox _chkEarlyStop = null!;
        private NumericUpDown _numPatience = null!;

        // Network
        private DataGridView _gridLayers = null!;
        private ComboBox _cmbLayerType = null!;
        private NumericUpDown _numIn = null!;
        private NumericUpDown _numOut = null!;
        private ComboBox _cmbActivation = null!;
        private ComboBox _cmbInit = null!;
        private Button _btnAddLayer = null!;
        private Button _btnRemoveLayer = null!;
        private Button _btnUp = null!;
        private Button _btnDown = null!;
        private Button _btnPreset = null!;

        private Button _btnRun = null!;
        private Button _btnStop = null!;
        private Button _btnClearLogs = null!;

        public TrainingStudioForm()
        {
            Text = "HyperAI Training Studio";
            Width = 1500;
            Height = 900;
            StartPosition = FormStartPosition.CenterScreen;
            BuildUi();
            LoadPreset("Spiral");
            _logTimer = new System.Windows.Forms.Timer { Interval = 200 };
            _logTimer.Tick += (_, _) => FlushLogs();
            _logTimer.Start();
        }

        private void BuildUi()
        {
            _split = new SplitContainer
            {
                Dock = DockStyle.Fill,
                Orientation = Orientation.Vertical,
                FixedPanel = FixedPanel.Panel1,
                IsSplitterFixed = false
            };

            var left = new Panel { Dock = DockStyle.Fill, AutoScroll = true, Padding = new Padding(8) };
            var right = new Panel { Dock = DockStyle.Fill, Padding = new Padding(8) };
            _split.Panel1.Controls.Add(left);
            _split.Panel2.Controls.Add(right);
            Controls.Add(_split);

            // Set min sizes / splitter distance after the control has a real size.
            Shown += (_, _) =>
            {
                try
                {
                    _split.Panel2MinSize = Math.Min(400, Math.Max(100, _split.Width - 700));
                    _split.Panel1MinSize = 590;
                    var target = 620;
                    var max = _split.Width - _split.Panel2MinSize - _split.SplitterWidth;
                    if (max >= _split.Panel1MinSize)
                        _split.SplitterDistance = Math.Max(_split.Panel1MinSize, Math.Min(target, max));
                }
                catch
                {
                    // Keep default layout if sizing is constrained.
                }
            };

            int y = 8;
            // Dataset
            var grpDataset = new GroupBox { Text = "Dataset", Left = 8, Top = y, Width = 560, Height = 150, Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right };
            grpDataset.Controls.Add(new Label { Text = "Dataset type", Left = 10, Top = 28, Width = 85 });
            _cmbDataset = new ComboBox { Left = 100, Top = 24, Width = 160, DropDownStyle = ComboBoxStyle.DropDownList };
            _cmbDataset.Items.AddRange(new object[] { "XOR", "Spiral", "Custom (CSV)" });
            _cmbDataset.SelectedIndexChanged += (_, _) => ApplyDatasetDefaults();
            grpDataset.Controls.Add(_cmbDataset);

            var btnPreset = new Button { Text = "Apply Dataset Preset", Left = 280, Top = 22, Width = 150 };
            btnPreset.Click += (_, _) => LoadPreset(_cmbDataset.SelectedItem?.ToString() ?? "Spiral");
            grpDataset.Controls.Add(btnPreset);

            grpDataset.Controls.Add(new Label { Text = "Samples per class", Left = 10, Top = 60, Width = 110 });
            _numSpiralSamples = new NumericUpDown { Left = 125, Top = 56, Width = 90, Minimum = 10, Maximum = 5000, Value = 1000 };
            grpDataset.Controls.Add(_numSpiralSamples);
            grpDataset.Controls.Add(new Label { Text = "Number of classes", Left = 230, Top = 60, Width = 110 });
            _numSpiralClasses = new NumericUpDown { Left = 345, Top = 56, Width = 70, Minimum = 2, Maximum = 10, Value = 3 };
            grpDataset.Controls.Add(_numSpiralClasses);
            grpDataset.Controls.Add(new Label { Text = "Random seed", Left = 430, Top = 60, Width = 80 });
            _numSpiralSeed = new NumericUpDown { Left = 510, Top = 56, Width = 45, Minimum = 0, Maximum = 999999, Value = 42 };
            grpDataset.Controls.Add(_numSpiralSeed);

            grpDataset.Controls.Add(new Label { Text = "Custom CSV file", Left = 10, Top = 95, Width = 100 });
            _txtCustomPath = new TextBox { Left = 115, Top = 92, Width = 360, PlaceholderText = "Path to CSV file (last column is the class label)" };
            grpDataset.Controls.Add(_txtCustomPath);
            var btnBrowse = new Button { Text = "Browse...", Left = 480, Top = 90, Width = 75 };
            btnBrowse.Click += (_, _) => BrowseCsv();
            grpDataset.Controls.Add(btnBrowse);

            left.Controls.Add(grpDataset);
            y += 160;

            // Network builder
            var grpNet = new GroupBox { Text = "Network Builder", Left = 8, Top = y, Width = 560, Height = 360, Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right };
            _gridLayers = new DataGridView
            {
                Left = 10, Top = 24, Width = 540, Height = 170,
                AllowUserToAddRows = false, AllowUserToDeleteRows = false,
                ReadOnly = true, SelectionMode = DataGridViewSelectionMode.FullRowSelect,
                MultiSelect = false, RowHeadersVisible = false, AutoSizeColumnsMode = DataGridViewAutoSizeColumnsMode.Fill,
                Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right
            };
            _gridLayers.Columns.Add("Type", "Layer Type");
            _gridLayers.Columns.Add("In", "Input Size");
            _gridLayers.Columns.Add("Out/Features", "Output Size / Features");
            _gridLayers.Columns.Add("Activation", "Activation Function");
            _gridLayers.Columns.Add("Initializer", "Weight Initializer");
            grpNet.Controls.Add(_gridLayers);

            int ly = 205;
            grpNet.Controls.Add(new Label { Text = "Layer type", Left = 10, Top = ly, Width = 75 });
            _cmbLayerType = new ComboBox { Left = 90, Top = ly - 4, Width = 120, DropDownStyle = ComboBoxStyle.DropDownList };
            _cmbLayerType.Items.AddRange(new object[] { "Dense", "BatchNorm", "Dropout" });
            _cmbLayerType.SelectedIndex = 0;
            grpNet.Controls.Add(_cmbLayerType);

            grpNet.Controls.Add(new Label { Text = "Input size", Left = 225, Top = ly, Width = 65 });
            _numIn = new NumericUpDown { Left = 295, Top = ly - 4, Width = 75, Minimum = 1, Maximum = 10000, Value = 2 };
            grpNet.Controls.Add(_numIn);

            grpNet.Controls.Add(new Label { Text = "Output size", Left = 385, Top = ly, Width = 75 });
            _numOut = new NumericUpDown { Left = 465, Top = ly - 4, Width = 75, Minimum = 1, Maximum = 10000, Value = 64 };
            grpNet.Controls.Add(_numOut);

            ly += 34;
            grpNet.Controls.Add(new Label { Text = "Activation function", Left = 10, Top = ly, Width = 110 });
            _cmbActivation = new ComboBox { Left = 125, Top = ly - 4, Width = 150, DropDownStyle = ComboBoxStyle.DropDownList };
            _cmbActivation.Items.AddRange(Enum.GetNames(typeof(ActivationFunctionType)));
            _cmbActivation.SelectedItem = "Relu";
            grpNet.Controls.Add(_cmbActivation);

            grpNet.Controls.Add(new Label { Text = "Weight initializer", Left = 290, Top = ly, Width = 100 });
            _cmbInit = new ComboBox { Left = 395, Top = ly - 4, Width = 145, DropDownStyle = ComboBoxStyle.DropDownList };
            _cmbInit.Items.AddRange(Enum.GetNames(typeof(InitializerType)));
            _cmbInit.SelectedItem = "He";
            grpNet.Controls.Add(_cmbInit);

            ly += 38;
            _btnAddLayer = new Button { Text = "Add Layer", Left = 10, Top = ly - 4, Width = 90 };
            _btnAddLayer.Click += (_, _) => AddLayerFromInputs();
            grpNet.Controls.Add(_btnAddLayer);
            _btnRemoveLayer = new Button { Text = "Remove Selected", Left = 110, Top = ly - 4, Width = 115 };
            _btnRemoveLayer.Click += (_, _) => RemoveSelectedLayer();
            grpNet.Controls.Add(_btnRemoveLayer);
            _btnUp = new Button { Text = "Move Up", Left = 235, Top = ly - 4, Width = 80 };
            _btnUp.Click += (_, _) => MoveLayer(-1);
            grpNet.Controls.Add(_btnUp);
            _btnDown = new Button { Text = "Move Down", Left = 325, Top = ly - 4, Width = 90 };
            _btnDown.Click += (_, _) => MoveLayer(1);
            grpNet.Controls.Add(_btnDown);
            _btnPreset = new Button { Text = "Load Preset", Left = 425, Top = ly - 4, Width = 115 };
            _btnPreset.Click += (_, _) => LoadPreset(_cmbDataset.SelectedItem?.ToString() ?? "Spiral");
            grpNet.Controls.Add(_btnPreset);

            grpNet.Controls.Add(new Label { Text = "Note: For multi-class classification, use an Identity output layer with Categorical Cross Entropy (logits).", Left = 10, Top = 322, Width = 540, Height = 30, ForeColor = Color.DimGray });
            left.Controls.Add(grpNet);
            y += 370;

            // Training
            var grpTrain = new GroupBox { Text = "Training Settings", Left = 8, Top = y, Width = 560, Height = 165, Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right };
            grpTrain.Controls.Add(new Label { Text = "Learning rate", Left = 10, Top = 30, Width = 85 });
            _numLearningRate = new NumericUpDown { Left = 100, Top = 26, Width = 90, DecimalPlaces = 4, Increment = 0.001M, Minimum = 0.0001M, Maximum = 10, Value = 0.01M };
            grpTrain.Controls.Add(_numLearningRate);
            grpTrain.Controls.Add(new Label { Text = "Number of epochs", Left = 210, Top = 30, Width = 110 });
            _numEpochs = new NumericUpDown { Left = 325, Top = 26, Width = 80, Minimum = 1, Maximum = 100000, Value = 200 };
            grpTrain.Controls.Add(_numEpochs);
            grpTrain.Controls.Add(new Label { Text = "Batch size", Left = 425, Top = 30, Width = 65 });
            _numBatchSize = new NumericUpDown { Left = 495, Top = 26, Width = 55, Minimum = 1, Maximum = 100000, Value = 3000 };
            grpTrain.Controls.Add(_numBatchSize);

            grpTrain.Controls.Add(new Label { Text = "Optimizer", Left = 10, Top = 66, Width = 85 });
            _cmbOptimizer = new ComboBox { Left = 100, Top = 62, Width = 140, DropDownStyle = ComboBoxStyle.DropDownList };
            _cmbOptimizer.Items.AddRange(new object[] { "Adam", "SGD" });
            _cmbOptimizer.SelectedIndex = 0;
            grpTrain.Controls.Add(_cmbOptimizer);
            grpTrain.Controls.Add(new Label { Text = "Loss function", Left = 260, Top = 66, Width = 85 });
            _cmbLoss = new ComboBox { Left = 350, Top = 62, Width = 200, DropDownStyle = ComboBoxStyle.DropDownList };
            _cmbLoss.Items.AddRange(new object[] { "CategoricalCrossEntropy", "BinaryCrossEntropy", "MeanSquaredError" });
            _cmbLoss.SelectedIndex = 0;
            grpTrain.Controls.Add(_cmbLoss);

            _chkEarlyStop = new CheckBox { Text = "Enable early stopping", Left = 10, Top = 100, Width = 160 };
            grpTrain.Controls.Add(_chkEarlyStop);
            grpTrain.Controls.Add(new Label { Text = "Patience (epochs)", Left = 180, Top = 101, Width = 110 });
            _numPatience = new NumericUpDown { Left = 295, Top = 98, Width = 70, Minimum = 1, Maximum = 1000, Value = 10 };
            grpTrain.Controls.Add(_numPatience);

            left.Controls.Add(grpTrain);
            y += 175;

            // Actions
            var actions = new Panel { Left = 8, Top = y, Width = 560, Height = 55, Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right };
            _btnRun = new Button { Text = "Start Training", Left = 0, Top = 8, Width = 130, Height = 38 };
            _btnRun.Click += async (_, _) => await RunAsync();
            actions.Controls.Add(_btnRun);
            _btnStop = new Button { Text = "Stop Training", Left = 140, Top = 8, Width = 130, Height = 38, Enabled = false };
            _btnStop.Click += (_, _) => _cts?.Cancel();
            actions.Controls.Add(_btnStop);
            _btnClearLogs = new Button { Text = "Clear Logs", Left = 280, Top = 8, Width = 110, Height = 38 };
            _btnClearLogs.Click += (_, _) => ClearLogs();
            actions.Controls.Add(_btnClearLogs);
            left.Controls.Add(actions);

            // Right side
            _rightTabs = new TabControl { Dock = DockStyle.Fill };

            var tabProgress = new TabPage("Training Progress");
            _prgEpoch = new ProgressBar { Left = 10, Top = 30, Width = 760, Height = 25, Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right };
            _prgBatch = new ProgressBar { Left = 10, Top = 90, Width = 760, Height = 25, Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right };
            tabProgress.Controls.Add(new Label { Text = "Epoch progress", Left = 10, Top = 8, Width = 150 });
            tabProgress.Controls.Add(_prgEpoch);
            tabProgress.Controls.Add(new Label { Text = "Batch progress", Left = 10, Top = 68, Width = 150 });
            tabProgress.Controls.Add(_prgBatch);
            _lblStatus = new Label { Text = "Ready", Left = 10, Top = 130, Width = 760, Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right };
            tabProgress.Controls.Add(_lblStatus);
            _txtProgress = MakeLogBox();
            _txtProgress.Top = 160; _txtProgress.Left = 10; _txtProgress.Width = 860; _txtProgress.Height = 560; _txtProgress.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Bottom;
            tabProgress.Controls.Add(_txtProgress);
            _rightTabs.TabPages.Add(tabProgress);

            _txtInfo = MakeLogBox(); _rightTabs.TabPages.Add(MakeTab("Information", _txtInfo));
            _txtDebug = MakeLogBox(); _rightTabs.TabPages.Add(MakeTab("Debug", _txtDebug));
            _txtTrace = MakeLogBox(); _rightTabs.TabPages.Add(MakeTab("Trace", _txtTrace));
            _txtErrors = MakeLogBox(); _rightTabs.TabPages.Add(MakeTab("Warnings and Errors", _txtErrors));
            _txtResult = MakeLogBox(); _txtResult.Font = new Font("Consolas", 10); _rightTabs.TabPages.Add(MakeTab("Results", _txtResult));

            right.Controls.Add(_rightTabs);
        }

        private static TextBox MakeLogBox() => new TextBox { Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Both, Dock = DockStyle.Fill, Font = new Font("Consolas", 9), WordWrap = false };

        private static TabPage MakeTab(string title, Control content)
        {
            var p = new TabPage(title);
            p.Controls.Add(content);
            return p;
        }
        private void BrowseCsv()
        {
            using var dlg = new OpenFileDialog { Filter = "CSV files (*.csv)|*.csv|All files (*.*)|*.*" };
            if (dlg.ShowDialog(this) == DialogResult.OK)
            {
                _txtCustomPath.Text = dlg.FileName;
            }
        }

        private void ApplyDatasetDefaults()
        {
            var ds = _cmbDataset.SelectedItem?.ToString();
            if (ds == "XOR")
            {
                _cmbLoss.SelectedItem = "BinaryCrossEntropy";
                _numBatchSize.Value = 4;
                _numEpochs.Value = 150;
                _numLearningRate.Value = 0.01M;
            }
            else if (ds == "Spiral")
            {
                _cmbLoss.SelectedItem = "CategoricalCrossEntropy";
                _numBatchSize.Value = 3000;
                _numEpochs.Value = 200;
                _numLearningRate.Value = 0.01M;
            }
            else
            {
                _cmbLoss.SelectedItem = "CategoricalCrossEntropy";
            }
        }

        private void LoadPreset(string dataset)
        {
            _gridLayers.Rows.Clear();
            if (dataset == "XOR")
            {
                _cmbDataset.SelectedItem = "XOR";
                AddLayerRow("Dense", 2, 4, "Tanh", "Xavier");
                AddLayerRow("Dense", 4, 1, "Sigmoid", "Xavier");
                _numBatchSize.Value = 4;
                _numEpochs.Value = 150;
                _cmbLoss.SelectedItem = "BinaryCrossEntropy";
            }
            else
            {
                _cmbDataset.SelectedItem = "Spiral";
                AddLayerRow("Dense", 2, 64, "Relu", "He");
                AddLayerRow("Dense", 64, 64, "Relu", "He");
                AddLayerRow("Dense", 64, 3, "Identity", "He");
                _numBatchSize.Value = 3000;
                _numEpochs.Value = 200;
                _cmbLoss.SelectedItem = "CategoricalCrossEntropy";
            }
        }

        private void AddLayerRow(string type, int input, int output, string activation, string init)
        {
            _gridLayers.Rows.Add(type, input, output, activation, init);
        }

        private void AddLayerFromInputs()
        {
            var type = _cmbLayerType.SelectedItem?.ToString() ?? "Dense";
            var act = _cmbActivation.SelectedItem?.ToString() ?? "Relu";
            var init = _cmbInit.SelectedItem?.ToString() ?? "He";
            AddLayerRow(type, (int)_numIn.Value, (int)_numOut.Value, act, init);
        }

        private void RemoveSelectedLayer()
        {
            if (_gridLayers.SelectedRows.Count > 0)
                _gridLayers.Rows.RemoveAt(_gridLayers.SelectedRows[0].Index);
        }

        private void MoveLayer(int dir)
        {
            if (_gridLayers.SelectedRows.Count == 0) return;
            int idx = _gridLayers.SelectedRows[0].Index;
            int newIdx = idx + dir;
            if (newIdx < 0 || newIdx >= _gridLayers.Rows.Count) return;
            var row = _gridLayers.Rows[idx];
            object?[] vals = new object?[row.Cells.Count];
            for (int i = 0; i < row.Cells.Count; i++) vals[i] = row.Cells[i].Value;
            _gridLayers.Rows.RemoveAt(idx);
            _gridLayers.Rows.Insert(newIdx, vals);
            _gridLayers.ClearSelection();
            _gridLayers.Rows[newIdx].Selected = true;
        }

        private void ClearLogs()
        {
            _logSink.Clear();
            _txtInfo.Clear(); _txtDebug.Clear(); _txtTrace.Clear(); _txtErrors.Clear(); _txtProgress.Clear();
        }

        private void FlushLogs()
        {
            var sbInfo = new StringBuilder();
            var sbDebug = new StringBuilder();
            var sbTrace = new StringBuilder();
            var sbErr = new StringBuilder();
            bool any = false;
            while (_logSink.TryDequeue(out var entry) && entry != null)
            {
                any = true;
                var line = entry.Formatted + Environment.NewLine;
                switch (entry.Level)
                {
                    case LogLevel.Trace:
                        sbTrace.Append(line);
                        break;
                    case LogLevel.Debug:
                        sbDebug.Append(line);
                        break;
                    case LogLevel.Information:
                        sbInfo.Append(line);
                        break;
                    default:
                        sbErr.Append(line);
                        break;
                }
            }
            if (!any) return;
            if (sbInfo.Length > 0) AppendLog(_txtInfo, sbInfo.ToString());
            if (sbDebug.Length > 0) AppendLog(_txtDebug, sbDebug.ToString());
            if (sbTrace.Length > 0) AppendLog(_txtTrace, sbTrace.ToString());
            if (sbErr.Length > 0) AppendLog(_txtErrors, sbErr.ToString());
        }

        private static void AppendLog(TextBox box, string text)
        {
            const int maxChars = 200000;
            box.AppendText(text);
            if (box.TextLength > maxChars)
            {
                box.Text = box.Text.Substring(box.TextLength - maxChars / 2);
                box.SelectionStart = box.TextLength;
                box.ScrollToCaret();
            }
        }

        private ILoggerFactory CreateLoggerFactory()
        {
            var services = new ServiceCollection();
            services.AddLogging(builder =>
            {
                builder.SetMinimumLevel(LogLevel.Trace);
                builder.AddProvider(new UiLoggerProvider(_logSink));
            });
            return services.BuildServiceProvider().GetRequiredService<ILoggerFactory>();
        }
        private async Task RunAsync()
        {
            if (_gridLayers.Rows.Count == 0)
            {
                MessageBox.Show(this, "Add at least one layer.", "Network", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }

            _btnRun.Enabled = false;
            _btnStop.Enabled = true;
            _txtResult.Clear();
            _txtProgress.Clear();
            ClearLogs();
            _cts = new CancellationTokenSource();

            try
            {
                var dataset = _cmbDataset.SelectedItem?.ToString() ?? "Spiral";
                var loggerFactory = CreateLoggerFactory();
                var progress = new Progress<(int epoch, int totalEpochs, int batch, int totalBatches, float loss)>(p =>
                {
                    if (InvokeRequired) { BeginInvoke(() => ReportProgress(p)); } else { ReportProgress(p); }
                });

                var ui = CaptureUiConfig();

                (float validationLoss, float accuracy, string summary) result;
                if (dataset == "XOR")
                    result = await Task.Run(() => RunXorAsync(loggerFactory, progress, _cts.Token, ui));
                else if (dataset == "Custom (CSV)")
                    result = await Task.Run(() => RunCustomAsync(loggerFactory, progress, _cts.Token, ui));
                else
                    result = await Task.Run(() => RunSpiralAsync(loggerFactory, progress, _cts.Token, ui));

                _txtResult.Text = $"Training Completed{Environment.NewLine}Final Validation Loss: {result.validationLoss:F6}{Environment.NewLine}Final Accuracy: {result.accuracy:P2}{Environment.NewLine}{Environment.NewLine}{result.summary}";
                _lblStatus.Text = $"Done. Loss={result.validationLoss:F6}, Accuracy={result.accuracy:P2}";
            }
            catch (OperationCanceledException)
            {
                _lblStatus.Text = "Cancelled.";
                _txtProgress.AppendText("Training cancelled." + Environment.NewLine);
            }
            catch (Exception ex)
            {
                _lblStatus.Text = "Error.";
                _txtResult.Text = ex.ToString();
            }
            finally
            {
                _btnRun.Enabled = true;
                _btnStop.Enabled = false;
                _cts?.Dispose();
                _cts = null;
            }
        }

        private void ReportProgress((int epoch, int totalEpochs, int batch, int totalBatches, float loss) p)
        {
            _prgEpoch.Maximum = Math.Max(1, p.totalEpochs);
            _prgEpoch.Value = Math.Min(p.epoch, _prgEpoch.Maximum);
            _prgBatch.Maximum = Math.Max(1, p.totalBatches);
            _prgBatch.Value = Math.Min(Math.Max(0, p.batch), _prgBatch.Maximum);
            _lblStatus.Text = $"Epoch {p.epoch}/{p.totalEpochs} Batch {Math.Max(0, p.batch)}/{p.totalBatches} Loss={p.loss:F6}";
            if (p.batch < 0)
                _txtProgress.AppendText($"Epoch {p.epoch}/{p.totalEpochs} - Validation Loss: {p.loss:F6}{Environment.NewLine}");
        }

        private NeuralNetwork<float> BuildNetwork(ILoggerFactory loggerFactory, UiRunConfig ui)
        {
            var factory = new NeuralNetworkFactory<float>(new SimpleVisualizer<float>(), loggerFactory);
            foreach (var layer in ui.Layers)
            {
                Enum.TryParse<ActivationFunctionType>(layer.activation, true, out var act);
                Enum.TryParse<InitializerType>(layer.initializer, true, out var init);

                switch (layer.type)
                {
                    case "BatchNorm":
                        factory.AddBatchNormalizationLayer(features: layer.b, momentum: 0.9f, epsilon: 1e-5f, affine: true);
                        break;
                    case "Dropout":
                        factory.AddDropoutLayer(dropoutRate: 0.2, name: $"Dropout_{layer.b}");
                        break;
                    default:
                        factory.AddDenseLayer(
                            inputSize: layer.a,
                            outputSize: layer.b,
                            activationFunction: act,
                            weightInitializer: init,
                            biasInitializer: InitializerType.Zero,
                            name: $"Dense_{layer.a}_{layer.b}");
                        break;
                }
            }
            return factory.Build();
        }

        private ILossFunction<float> BuildLoss(UiRunConfig ui)
        {
            return ui.Loss switch
            {
                "BinaryCrossEntropy" => new BinaryCrossEntropyLoss<float>(),
                "MeanSquaredError" => new MeanSquaredError<float>(),
                _ => new CategoricalCrossEntropyLoss<float>(axis: -1, labelSmoothing: 0.0)
            };
        }

        private IOptimizer<float> BuildOptimizer(UiRunConfig ui)
        {
            return ui.Optimizer switch
            {
                "SGD" => new SGDOptimizer<float>(ui.LearningRate),
                _ => new AdamOptimizer<float>(ui.LearningRate, 0.9f, 0.999f)
            };
        }
        private async Task<(float validationLoss, float accuracy, string summary)> RunXorAsync(ILoggerFactory loggerFactory, IProgress<(int epoch, int totalEpochs, int batch, int totalBatches, float loss)> progress, CancellationToken ct, UiRunConfig ui)
        {
            float[,] inputsArray = { { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 } };
            float[,] targetsArray = { { 0 }, { 1 }, { 1 }, { 0 } };
            var input = TensorFromArray(inputsArray);
            var target = TensorFromArray(targetsArray);

            using var network = BuildNetwork(loggerFactory, ui);
            var loss = BuildLoss(ui);
            var opt = BuildOptimizer(ui);
            var trainer = new Trainer<float>(network, loss, opt,
                loggerFactory.CreateLogger<Trainer<float>>(),
                ui.Epochs, ui.BatchSize, null, null,
                loggerFactory.CreateLogger<Evaluator<float>>());
            trainer.UseEarlyStopping = ui.EarlyStop;
            trainer.EarlyStoppingPatience = ui.Patience;

            int totalBatches = (input.Shape[0] + ui.BatchSize - 1) / ui.BatchSize;
            trainer.BatchCompleted += (e, b, l) => progress.Report((e, trainer.Epochs, b, totalBatches, l));
            trainer.EpochCompleted += (e, total, v) => progress.Report((e, total, -1, totalBatches, v));

            await trainer.TrainAsync(input, target, input, target, ct);

            var preds = await network.ForwardAsync(input);
            int correct = 0;
            for (int i = 0; i < preds.Shape[0]; i++)
            {
                int pred = preds[i, 0] >= 0.5f ? 1 : 0;
                int actual = target[i, 0] >= 0.5f ? 1 : 0;
                if (pred == actual) correct++;
            }
            float acc = (float)correct / preds.Shape[0];
            float valLoss = loss.ComputeLoss(preds, target);

            var sb = new StringBuilder();
            sb.AppendLine("Predictions:");
            for (int i = 0; i < preds.Shape[0]; i++)
                sb.AppendLine($"Input: {inputsArray[i, 0]}, {inputsArray[i, 1]} => Pred={preds[i, 0]:F4} Target={target[i, 0]}");
            sb.AppendLine();
            sb.AppendLine(network.GetNetworkSummary());
            return (valLoss, acc, sb.ToString());
        }

        private async Task<(float validationLoss, float accuracy, string summary)> RunSpiralAsync(ILoggerFactory loggerFactory, IProgress<(int epoch, int totalEpochs, int batch, int totalBatches, float loss)> progress, CancellationToken ct, UiRunConfig ui)
        {
            int samples = ui.SpiralSamples;
            int classes = ui.SpiralClasses;
            int seed = ui.SpiralSeed;
            var config = new SpiralDataset.SpiralConfig(samplesPerClass: samples, numClasses: classes, noiseLevel: 0.05f, turnsMultiplier: 2.0f, randomSeed: seed);
            var (trainData, trainLabels) = SpiralDataset.Generate(config);
            var (valData, valLabels) = SpiralDataset.GenerateTestSet(config);

            using var network = BuildNetwork(loggerFactory, ui);
            var loss = BuildLoss(ui);
            var opt = BuildOptimizer(ui);
            var trainer = new Trainer<float>(network, loss, opt,
                loggerFactory.CreateLogger<Trainer<float>>(),
                ui.Epochs, ui.BatchSize, null, null,
                loggerFactory.CreateLogger<Evaluator<float>>());
            trainer.UseEarlyStopping = ui.EarlyStop;
            trainer.EarlyStoppingPatience = ui.Patience;

            int totalBatches = (trainData.Shape[0] + ui.BatchSize - 1) / ui.BatchSize;
            trainer.BatchCompleted += (e, b, l) => progress.Report((e, trainer.Epochs, b, totalBatches, l));
            trainer.EpochCompleted += (e, total, v) => progress.Report((e, total, -1, totalBatches, v));

            await trainer.TrainAsync(trainData, trainLabels, valData, valLabels, ct);

            var predictions = await network.ForwardAsync(valData);
            int correct = 0;
            for (int i = 0; i < valData.Shape[0]; i++)
            {
                int pred = ArgMaxRow(predictions, i);
                int actual = ArgMaxRow(valLabels, i);
                if (pred == actual) correct++;
            }
            float acc = valData.Shape[0] == 0 ? 0 : (float)correct / valData.Shape[0];
            float valLoss = loss.ComputeLoss(predictions, valLabels);

            var sb = new StringBuilder();
            sb.AppendLine($"Dataset: Spiral (classes={classes}, samples/class={samples}, seed={seed})");
            sb.AppendLine($"Train: {trainData.Shape[0]} samples, Validation: {valData.Shape[0]} samples");
            sb.AppendLine();
            sb.AppendLine(network.GetNetworkSummary());
            return (valLoss, acc, sb.ToString());
        }

        private async Task<(float validationLoss, float accuracy, string summary)> RunCustomAsync(ILoggerFactory loggerFactory, IProgress<(int epoch, int totalEpochs, int batch, int totalBatches, float loss)> progress, CancellationToken ct, UiRunConfig ui)
        {
            var path = ui.CustomPath;
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
                throw new FileNotFoundException("Custom CSV file not found.", path);

            var (data, labels, classCount) = LoadCsvClassification(path);
            // simple split 80/20
            int n = data.Shape[0];
            int trainN = Math.Max(1, (int)(n * 0.8));
            int valN = n - trainN;
            if (valN <= 0) { valN = 1; trainN = n - 1; }
            var trainData = SliceRows(data, 0, trainN);
            var trainLabels = SliceRows(labels, 0, trainN);
            var valData = SliceRows(data, trainN, valN);
            var valLabels = SliceRows(labels, trainN, valN);

            using var network = BuildNetwork(loggerFactory, ui);
            var loss = BuildLoss(ui);
            var opt = BuildOptimizer(ui);
            var trainer = new Trainer<float>(network, loss, opt,
                loggerFactory.CreateLogger<Trainer<float>>(),
                ui.Epochs, ui.BatchSize, null, null,
                loggerFactory.CreateLogger<Evaluator<float>>());
            trainer.UseEarlyStopping = ui.EarlyStop;
            trainer.EarlyStoppingPatience = ui.Patience;

            int totalBatches = (trainData.Shape[0] + ui.BatchSize - 1) / ui.BatchSize;
            trainer.BatchCompleted += (e, b, l) => progress.Report((e, trainer.Epochs, b, totalBatches, l));
            trainer.EpochCompleted += (e, total, v) => progress.Report((e, total, -1, totalBatches, v));

            await trainer.TrainAsync(trainData, trainLabels, valData, valLabels, ct);

            var predictions = await network.ForwardAsync(valData);
            int correct = 0;
            for (int i = 0; i < valData.Shape[0]; i++)
            {
                int pred = ArgMaxRow(predictions, i);
                int actual = ArgMaxRow(valLabels, i);
                if (pred == actual) correct++;
            }
            float acc = valData.Shape[0] == 0 ? 0 : (float)correct / valData.Shape[0];
            float valLoss = loss.ComputeLoss(predictions, valLabels);

            var sb = new StringBuilder();
            sb.AppendLine($"Dataset: Custom CSV ({Path.GetFileName(path)})");
            sb.AppendLine($"Samples: {n}, Features: {data.Shape[1]}, Classes: {classCount}");
            sb.AppendLine($"Train: {trainN}, Validation: {valN}");
            sb.AppendLine();
            sb.AppendLine(network.GetNetworkSummary());
            return (valLoss, acc, sb.ToString());
        }

        private static (Tensor<float> data, Tensor<float> labels, int classCount) LoadCsvClassification(string path)
        {
            var lines = File.ReadAllLines(path)
                .Where(l => !string.IsNullOrWhiteSpace(l))
                .ToList();
            if (lines.Count == 0) throw new InvalidOperationException("CSV is empty.");

            // skip header if first token is not numeric
            int start = 0;
            var firstParts = SplitCsvLine(lines[0]);
            if (firstParts.Length > 0 && !float.TryParse(firstParts[0], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out _))
                start = 1;

            var rows = new List<float[]>();
            var labelInts = new List<int>();
            for (int i = start; i < lines.Count; i++)
            {
                var parts = SplitCsvLine(lines[i]);
                if (parts.Length < 2) continue;
                var vals = parts.Select(p => float.Parse(p, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
                rows.Add(vals);
            }
            if (rows.Count == 0) throw new InvalidOperationException("No data rows found in CSV.");

            int cols = rows[0].Length;
            int featureCount = cols - 1;
            int n = rows.Count;
            var data = new Tensor<float>(new[] { n, featureCount });
            for (int i = 0; i < n; i++)
            {
                var row = rows[i];
                for (int j = 0; j < featureCount; j++) data[i, j] = row[j];
                labelInts.Add((int)Math.Round(row[cols - 1]));
            }

            int classCount = labelInts.Max() + 1;
            var labels = new Tensor<float>(new[] { n, classCount });
            for (int i = 0; i < n; i++)
            {
                int cls = Math.Clamp(labelInts[i], 0, classCount - 1);
                labels[i, cls] = 1f;
            }
            return (data, labels, classCount);
        }

        private static string[] SplitCsvLine(string line)
        {
            return line.Split(new[] { ',', ';', '\t' }, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        }

        private static Tensor<float> SliceRows(Tensor<float> t, int start, int length)
        {
            var result = new Tensor<float>(new[] { length, t.Shape[1] });
            for (int i = 0; i < length; i++)
                for (int j = 0; j < t.Shape[1]; j++)
                    result[i, j] = t[start + i, j];
            return result;
        }

        private static int ArgMaxRow(Tensor<float> t, int row)
        {
            int best = 0;
            float bestV = t[row, 0];
            for (int j = 1; j < t.Shape[1]; j++)
            {
                float v = t[row, j];
                if (v > bestV) { bestV = v; best = j; }
            }
            return best;
        }

        private static Tensor<float> TensorFromArray(float[,] array)
        {
            int dim0 = array.GetLength(0);
            int dim1 = array.GetLength(1);
            var tensor = new Tensor<float>(dim0, dim1);
            for (int i = 0; i < dim0; i++)
                for (int j = 0; j < dim1; j++)
                    tensor[i, j] = array[i, j];
            return tensor;
        }
        private sealed class UiRunConfig
        {
            public List<(string type, int a, int b, string activation, string initializer)> Layers { get; } = new();
            public string Loss { get; init; } = "CategoricalCrossEntropy";
            public string Optimizer { get; init; } = "Adam";
            public float LearningRate { get; init; } = 0.01f;
            public int Epochs { get; init; } = 200;
            public int BatchSize { get; init; } = 3000;
            public bool EarlyStop { get; init; }
            public int Patience { get; init; } = 10;
            public int SpiralSamples { get; init; } = 1000;
            public int SpiralClasses { get; init; } = 3;
            public int SpiralSeed { get; init; } = 42;
            public string CustomPath { get; init; } = "";
        }

        private UiRunConfig CaptureUiConfig()
        {
            var cfg = new UiRunConfig
            {
                Loss = _cmbLoss.SelectedItem?.ToString() ?? "CategoricalCrossEntropy",
                Optimizer = _cmbOptimizer.SelectedItem?.ToString() ?? "Adam",
                LearningRate = (float)_numLearningRate.Value,
                Epochs = (int)_numEpochs.Value,
                BatchSize = (int)_numBatchSize.Value,
                EarlyStop = _chkEarlyStop.Checked,
                Patience = (int)_numPatience.Value,
                SpiralSamples = (int)_numSpiralSamples.Value,
                SpiralClasses = (int)_numSpiralClasses.Value,
                SpiralSeed = (int)_numSpiralSeed.Value,
                CustomPath = _txtCustomPath.Text?.Trim() ?? ""
            };
            foreach (DataGridViewRow row in _gridLayers.Rows)
            {
                cfg.Layers.Add((
                    row.Cells[0].Value?.ToString() ?? "Dense",
                    Convert.ToInt32(row.Cells[1].Value ?? 1),
                    Convert.ToInt32(row.Cells[2].Value ?? 1),
                    row.Cells[3].Value?.ToString() ?? "Relu",
                    row.Cells[4].Value?.ToString() ?? "He"
                ));
            }
            return cfg;
        }
    }
}


