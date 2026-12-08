namespace HyperAI_UI.Controls.NetworkConfigControls
{
    partial class NetworkConfigControl
    {
        /// <summary> 
        /// Required designer variable.
        /// </summary>
        private System.ComponentModel.IContainer components = null;

        /// <summary> 
        /// Clean up any resources being used.
        /// </summary>
        /// <param name="disposing">true if managed resources should be disposed; otherwise, false.</param>
        protected override void Dispose(bool disposing)
        {
            if (disposing && (components != null))
            {
                components.Dispose();
            }
            base.Dispose(disposing);
        }

        #region Component Designer generated code

        /// <summary> 
        /// Required method for Designer support - do not modify 
        /// the contents of this method with the code editor.
        /// </summary>
        private void InitializeComponent()
        {
            flpLayers = new FlowLayoutPanel();
            SuspendLayout();
            // 
            // flpLayers
            // 
            flpLayers.Location = new Point(3, 161);
            flpLayers.Name = "flpLayers";
            flpLayers.Size = new Size(843, 191);
            flpLayers.TabIndex = 0;
            // 
            // LayerConfigControl
            // 
            AutoScaleDimensions = new SizeF(7F, 15F);
            AutoScaleMode = AutoScaleMode.Font;
            Controls.Add(flpLayers);
            Name = "LayerConfigControl";
            Size = new Size(849, 355);
            ResumeLayout(false);
        }

        #endregion

        private FlowLayoutPanel flpLayers;
    }
}
