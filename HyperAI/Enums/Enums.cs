namespace HyperAI.Enums
{
    //public enum LayerType
    //{
    //    InputLayer,
    //    HiddenLayer,
    //    OutputLayer
    //}

    

    public enum MinimizeFunctionType
    {
        None,
    }

    

    

    public enum BiasUpdateStrategyType
    {
        Default,
        Adam,
        RMSprop,
        AdaGrad
        // Add more as needed
    }

    //public enum NeuronType
    //{
    //    Standard,
    //    Convolutional,
    //    Recurrent,   // For RNNs (Recurrent Neural Networks)
    //    LSTM,        // For Long Short-Term Memory units
    //    GRU          // For Gated Recurrent Units
    //}

    public enum PaddingMode
    {
        Valid,
        Same
    }
}
