using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.ActivationFunctions.Factory;
using Microsoft.Extensions.Logging;
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Data;
using System.Drawing;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;
using static System.ComponentModel.Design.ObjectSelectorEditor;

namespace HyperAI_UI.Controls.ActivationFunctionControls
{
    public partial class ActivationFunctionControl : UserControl
    {
        public IActivationFunction<float>? GetActivationFunction(ILoggerFactory? loggerFactory = null)
        {
            return ActivationFunctionFactory<float>.Create(
                SelectedActivationFunction,
                loggerFactory,
                ShowAlpha(SelectedActivationFunction) ? AlphaValue : default,
                ShowPieces(SelectedActivationFunction) ? PiecesValue : default,
                ShowAxis(SelectedActivationFunction) ? AxisValue : default
            );
        }

        public ActivationFunctionControl()
        {
            InitializeComponent();
            PopulateActivationFunctions();
        }

        public ActivationFunctionType SelectedActivationFunction => GetActivationFunctionType(cboActivationFunction.SelectedItem.ToString());
        public float AlphaValue => float.Parse(txtAlpha.Text);
        public int PiecesValue => int.Parse(txtPieces.Text);
        public int AxisValue => int.Parse(txtAxis.Text);

        private void PopulateActivationFunctions()
        {
            cboActivationFunction.Items.AddRange(Enum.GetNames(typeof(ActivationFunctionType)));
            cboActivationFunction.SelectedIndexChanged += cboActivationFunction_SelectedIndexChanged;
        }

        private void cboActivationFunction_SelectedIndexChanged(object sender, EventArgs e)
        {
            // Show or hide additional settings based on selected function
            var selected = SelectedActivationFunction;
            grpAlpha.Visible = ShowAlpha(selected);
            grpPieces.Visible = ShowPieces(selected);
            grpAxis.Visible = ShowAxis(selected);
        }

        private bool ShowAlpha(ActivationFunctionType selectedType)
        {
            return selectedType == ActivationFunctionType.LeakyReLU || selectedType == ActivationFunctionType.PReLU || selectedType == ActivationFunctionType.ELU;
        }

        private bool ShowPieces(ActivationFunctionType selectedType)
        {
            return selectedType == ActivationFunctionType.Maxout;
        }

        private bool ShowAxis(ActivationFunctionType selectedType)
        {
            return selectedType == ActivationFunctionType.Softmax;
        }

        private ActivationFunctionType GetActivationFunctionType(string activationFunctionName)
        {
            return Enum.TryParse(activationFunctionName, out ActivationFunctionType result) ? result : ActivationFunctionType.None;
        }
    }
}
