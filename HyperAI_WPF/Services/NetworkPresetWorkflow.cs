using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Services;

/// <summary>
/// Handles the follow-up work after a network preset is applied:
/// named presets copy training values, recommended/Conv2D presets reapply dataset defaults.
/// </summary>
public sealed class NetworkPresetWorkflow
{
    public NetworkPresetWorkflow(
        NetworkViewModel network,
        DatasetViewModel dataset,
        TrainingConfigurationViewModel training,
        Action<string> setStatus)
    {
        network.PresetApplied = application =>
        {
            switch (application.FollowUp)
            {
                case NetworkPresetFollowUp.NamedNetworkPreset when application.NamedPreset != null:
                    training.ApplyNamedPreset(application.NamedPreset);
                    break;

                case NetworkPresetFollowUp.DatasetDefaults:
                    DatasetDefaultsApplier.Apply(dataset, training, dataset.SelectedDataset);
                    break;
            }

            setStatus(application.Status);
        };
    }
}
