namespace HyperAI_UI.Controls.LayerConfigControls
{
    partial class LayerConfigControl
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
            lblLayerNumber = new Label();
            nudNeurons = new NumericUpDown();
            cboActivationFunction = new ComboBox();
            comboBox2 = new ComboBox();
            label2 = new Label();
            comboBox3 = new ComboBox();
            label3 = new Label();
            label1 = new Label();
            ((System.ComponentModel.ISupportInitialize)nudNeurons).BeginInit();
            SuspendLayout();
            // 
            // lblLayerNumber
            // 
            lblLayerNumber.AutoSize = true;
            lblLayerNumber.ForeColor = SystemColors.Highlight;
            lblLayerNumber.Location = new Point(82, 5);
            lblLayerNumber.Name = "lblLayerNumber";
            lblLayerNumber.Size = new Size(104, 15);
            lblLayerNumber.TabIndex = 0;
            lblLayerNumber.Text = "labelLayerNumber";
            // 
            // nudNeurons
            // 
            nudNeurons.Location = new Point(82, 28);
            nudNeurons.Name = "nudNeurons";
            nudNeurons.Size = new Size(70, 23);
            nudNeurons.TabIndex = 1;
            // 
            // cboActivationFunction
            // 
            cboActivationFunction.FormattingEnabled = true;
            cboActivationFunction.Location = new Point(140, 57);
            cboActivationFunction.Name = "cboActivationFunction";
            cboActivationFunction.Size = new Size(218, 23);
            cboActivationFunction.TabIndex = 2;
            // 
            // comboBox2
            // 
            comboBox2.FormattingEnabled = true;
            comboBox2.Location = new Point(422, 59);
            comboBox2.Name = "comboBox2";
            comboBox2.Size = new Size(121, 23);
            comboBox2.TabIndex = 2;
            // 
            // label2
            // 
            label2.AutoSize = true;
            label2.Location = new Point(18, 30);
            label2.Name = "label2";
            label2.Size = new Size(58, 15);
            label2.TabIndex = 0;
            label2.Text = "Neurons :";
            // 
            // comboBox3
            // 
            comboBox3.FormattingEnabled = true;
            comboBox3.Location = new Point(422, 88);
            comboBox3.Name = "comboBox3";
            comboBox3.Size = new Size(121, 23);
            comboBox3.TabIndex = 2;
            // 
            // label3
            // 
            label3.AutoSize = true;
            label3.Location = new Point(18, 60);
            label3.Name = "label3";
            label3.Size = new Size(114, 15);
            label3.TabIndex = 0;
            label3.Text = "Activation Function:";
            // 
            // label1
            // 
            label1.AutoSize = true;
            label1.Location = new Point(3, 5);
            label1.Name = "label1";
            label1.Size = new Size(73, 15);
            label1.TabIndex = 0;
            label1.Text = "Layer Name:";
            // 
            // LayerConfigControl
            // 
            AutoScaleDimensions = new SizeF(7F, 15F);
            AutoScaleMode = AutoScaleMode.Font;
            Controls.Add(comboBox3);
            Controls.Add(comboBox2);
            Controls.Add(cboActivationFunction);
            Controls.Add(label3);
            Controls.Add(label2);
            Controls.Add(nudNeurons);
            Controls.Add(label1);
            Controls.Add(lblLayerNumber);
            Name = "LayerConfigControl";
            Size = new Size(786, 123);
            ((System.ComponentModel.ISupportInitialize)nudNeurons).EndInit();
            ResumeLayout(false);
            PerformLayout();
        }

        #endregion

        private Label lblLayerNumber;
        private NumericUpDown nudNeurons;
        private ComboBox cboActivationFunction;
        private ComboBox comboBox2;
        private Label label2;
        private ComboBox comboBox3;
        private Label label3;
        private Label label1;
    }
}
