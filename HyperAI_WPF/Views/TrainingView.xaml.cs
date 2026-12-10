using System.Windows.Controls;

namespace HyperAI_WPF.Views;

public partial class TrainingView : UserControl
{
    public TrainingView()
    {
        InitializeComponent();
    }

    public ComboBox CmbLossView => (ComboBox)FindName("CmbLoss");
    public Wpf.Ui.Controls.NumberBox TxtBatchSizeView => (Wpf.Ui.Controls.NumberBox)FindName("TxtBatchSize");
    public Wpf.Ui.Controls.NumberBox TxtEpochsView => (Wpf.Ui.Controls.NumberBox)FindName("TxtEpochs");
    public Wpf.Ui.Controls.NumberBox TxtLearningRateView => (Wpf.Ui.Controls.NumberBox)FindName("TxtLearningRate");
    public Wpf.Ui.Controls.NumberBox TxtGradientClipView => (Wpf.Ui.Controls.NumberBox)FindName("TxtGradientClip");
    public ComboBox CmbOptimizerView => (ComboBox)FindName("CmbOptimizer");
    public Wpf.Ui.Controls.NumberBox TxtAdamBeta1View => (Wpf.Ui.Controls.NumberBox)FindName("TxtAdamBeta1");
    public Wpf.Ui.Controls.NumberBox TxtAdamBeta2View => (Wpf.Ui.Controls.NumberBox)FindName("TxtAdamBeta2");
    public CheckBox ChkEarlyStoppingView => (CheckBox)FindName("ChkEarlyStopping");
    public Wpf.Ui.Controls.NumberBox TxtEarlyStopPatienceView => (Wpf.Ui.Controls.NumberBox)FindName("TxtEarlyStopPatience");
    public Wpf.Ui.Controls.NumberBox TxtEarlyStopMinDeltaView => (Wpf.Ui.Controls.NumberBox)FindName("TxtEarlyStopMinDelta");
    public ComboBox CmbRegularizationView => (ComboBox)FindName("CmbRegularization");
    public Wpf.Ui.Controls.NumberBox TxtRegularizationLambdaView => (Wpf.Ui.Controls.NumberBox)FindName("TxtRegularizationLambda");
    public ComboBox CmbSchedulerView => (ComboBox)FindName("CmbScheduler");
    public Wpf.Ui.Controls.NumberBox TxtSchedulerDecayRateView => (Wpf.Ui.Controls.NumberBox)FindName("TxtSchedulerDecayRate");
    public Wpf.Ui.Controls.NumberBox TxtSchedulerDecayStepsView => (Wpf.Ui.Controls.NumberBox)FindName("TxtSchedulerDecaySteps");
}
