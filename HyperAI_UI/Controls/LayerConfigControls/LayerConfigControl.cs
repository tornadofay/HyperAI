using HyperMath.src.Core.ActivationFunctions;
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Data;
using System.Drawing;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace HyperAI_UI.Controls.LayerConfigControls
{
    public partial class LayerConfigControl : UserControl
    {
        public string LayerName
        {
            get => lblLayerNumber.Text;
            set => lblLayerNumber.Text = value;
        }

        public int Neurons
        {
            get => (int)nudNeurons.Value;
            set => nudNeurons.Value = value;
        }

        public ActivationFunctionType ActivationFunction
        {
            get => GetActivationFunctionType(cboActivationFunction.SelectedItem.ToString());
            set => cboActivationFunction.SelectedItem = value.ToString();
        }

        public LayerConfigControl()
        {
            InitializeComponent();
            PopulateActivationFunctions();
        }

        private void PopulateActivationFunctions()
        {
            cboActivationFunction.Items.AddRange(new string[] { "ReLU", "Sigmoid", "Tanh", "Softmax","LeakyReLU",
                "Identity" ,
                "ArcTan" ,
                "PReLU" ,
                "ELU" ,
                "SELU" ,
                "Swish" ,
                "GELU" ,
                "Maxout" ,
                "BinaryStep" ,
                "Softplus" ,
                "Mish" ,
                "HardSigmoid" ,
                "HardTanh" ,
                "None" });
            cboActivationFunction.SelectedIndex = 0; // Default to ReLU
        }

        private ActivationFunctionType GetActivationFunctionType(string activationFunction)
        {
            return activationFunction switch
            {
                "ReLU" => ActivationFunctionType.Relu,
                "Sigmoid" => ActivationFunctionType.Sigmoid,
                "Tanh" => ActivationFunctionType.Tanh,
                "Softmax" => ActivationFunctionType.Softmax,
                "LeakyReLU" => ActivationFunctionType.LeakyReLU,
                "Identity" => ActivationFunctionType.Identity,
                "ArcTan" => ActivationFunctionType.ArcTan,
                "PReLU" => ActivationFunctionType.PReLU,
                "ELU" => ActivationFunctionType.ELU,
                "SELU" => ActivationFunctionType.SELU,
                "Swish" => ActivationFunctionType.Swish,
                "GELU" => ActivationFunctionType.GELU,
                "Maxout" => ActivationFunctionType.Maxout,
                "BinaryStep" => ActivationFunctionType.BinaryStep,
                "Softplus" => ActivationFunctionType.Softplus,
                "Mish" => ActivationFunctionType.Mish,
                "HardSigmoid" => ActivationFunctionType.HardSigmoid,
                "HardTanh" => ActivationFunctionType.HardTanh,
                "None" => ActivationFunctionType.None,
                _ => ActivationFunctionType.None,
            };
        }
    }
}
