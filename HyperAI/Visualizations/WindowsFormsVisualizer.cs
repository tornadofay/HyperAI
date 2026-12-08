using HyperAI.Core.Layers;
using HyperAI.Core.NeuralNetworks;
using HyperAI.Core.Trainings.Metrics;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using static System.Net.Mime.MediaTypeNames;
using System.Numerics;
using System.Threading;
using HyperAI.Core.NeuralNetworks;
using HyperAI.Core.Layers;

namespace HyperAI.Visualizations
{
    //public class WindowsFormsVisualizer<T> : IVisualizer<T>
    //    where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    //{
    //    private Thread visualizationThread;

    //    public void VisualizeNetwork(NeuralNetwork<T> network)
    //    {
    //        visualizationThread = new Thread(() =>
    //        {
    //            Application.EnableVisualStyles();
    //            Application.SetCompatibleTextRenderingDefault(false);

    //            Form form = new Form
    //            {
    //                Text = "Neural Network Structure",
    //                Width = 600,
    //                Height = 400
    //            };

    //            TreeView treeView = new TreeView
    //            {
    //                Dock = DockStyle.Fill
    //            };

    //            TreeNode rootNode = new TreeNode("Neural Network");
    //            treeView.Nodes.Add(rootNode);

    //            int layerIndex = 1;
    //            foreach (var layer in network.Layers)
    //            {
    //                TreeNode layerNode = new TreeNode($"Layer {layerIndex}: {layer.Name}");
    //                layerNode.Nodes.Add($"Type: {layer.GetType().Name}");
    //                layerNode.Nodes.Add($"Inputs: {layer.NumInputs}");
    //                layerNode.Nodes.Add($"Outputs: {layer.NumOutputs}");
    //                layerNode.Nodes.Add($"Parameters: {layer.TotalParameters}");
    //                rootNode.Nodes.Add(layerNode);
    //                layerIndex++;
    //            }

    //            form.Controls.Add(treeView);
    //            Application.Run(form);
    //        });

    //        visualizationThread.SetApartmentState(ApartmentState.STA);
    //        visualizationThread.Start();
    //    }

    //    public void VisualizeLayer(ILayer<T> layer)
    //    {
    //        MessageBox.Show(layer.GetSummary(), "Layer Details");
    //    }
    //}
}
