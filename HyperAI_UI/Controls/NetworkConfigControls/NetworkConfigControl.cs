using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Data;
using System.Drawing;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace HyperAI_UI.Controls.NetworkConfigControls
{
    public partial class NetworkConfigControl : UserControl
    {
        public NetworkConfigControl()
        {
            InitializeComponent();
        }

        private List<NetworkConfigControl> layerControls = new List<NetworkConfigControl>();

        private void UpdateLayerControls(int numberOfLayers)
        {
            // Clear existing controls
            flpLayers.Controls.Clear();
            layerControls.Clear();

            for (int i = 0; i < numberOfLayers; i++)
            {
                var layerControl = new NetworkConfigControl
                {
                  //  LayerNumber = i + 1
                };
                flpLayers.Controls.Add(layerControl);
                layerControls.Add(layerControl);
            }
        }
    }
}
