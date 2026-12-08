namespace HyperAI_UI.Controls.ActivationFunctionControls
{
    partial class ActivationFunctionControl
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
            cboActivationFunction = new ComboBox();
            label3 = new Label();
            grpAlpha = new GroupBox();
            txtAlpha = new TextBox();
            grpAxis = new GroupBox();
            txtAxis = new TextBox();
            grpPieces = new GroupBox();
            txtPieces = new TextBox();
            grpAlpha.SuspendLayout();
            grpAxis.SuspendLayout();
            grpPieces.SuspendLayout();
            SuspendLayout();
            // 
            // cboActivationFunction
            // 
            cboActivationFunction.FormattingEnabled = true;
            cboActivationFunction.Location = new Point(124, 15);
            cboActivationFunction.Name = "cboActivationFunction";
            cboActivationFunction.Size = new Size(220, 23);
            cboActivationFunction.TabIndex = 4;
            // 
            // label3
            // 
            label3.AutoSize = true;
            label3.Location = new Point(5, 19);
            label3.Name = "label3";
            label3.Size = new Size(114, 15);
            label3.TabIndex = 3;
            label3.Text = "Activation Function:";
            // 
            // grpAlpha
            // 
            grpAlpha.Controls.Add(txtAlpha);
            grpAlpha.Location = new Point(350, 3);
            grpAlpha.Name = "grpAlpha";
            grpAlpha.Size = new Size(63, 47);
            grpAlpha.TabIndex = 5;
            grpAlpha.TabStop = false;
            grpAlpha.Text = "Alpha";
            grpAlpha.Visible = false;
            // 
            // txtAlpha
            // 
            txtAlpha.Location = new Point(6, 18);
            txtAlpha.Name = "txtAlpha";
            txtAlpha.Size = new Size(51, 23);
            txtAlpha.TabIndex = 6;
            txtAlpha.Text = "0.00";
            txtAlpha.TextAlign = HorizontalAlignment.Center;
            // 
            // grpAxis
            // 
            grpAxis.Controls.Add(txtAxis);
            grpAxis.Location = new Point(420, 3);
            grpAxis.Name = "grpAxis";
            grpAxis.Size = new Size(63, 47);
            grpAxis.TabIndex = 5;
            grpAxis.TabStop = false;
            grpAxis.Text = "Axis";
            grpAxis.Visible = false;
            // 
            // txtAxis
            // 
            txtAxis.Location = new Point(6, 18);
            txtAxis.Name = "txtAxis";
            txtAxis.Size = new Size(51, 23);
            txtAxis.TabIndex = 6;
            txtAxis.Text = "-1";
            txtAxis.TextAlign = HorizontalAlignment.Center;
            // 
            // grpPieces
            // 
            grpPieces.Controls.Add(txtPieces);
            grpPieces.Location = new Point(490, 3);
            grpPieces.Name = "grpPieces";
            grpPieces.Size = new Size(63, 47);
            grpPieces.TabIndex = 5;
            grpPieces.TabStop = false;
            grpPieces.Text = "Pieces";
            grpPieces.Visible = false;
            // 
            // txtPieces
            // 
            txtPieces.Location = new Point(6, 22);
            txtPieces.Name = "txtPieces";
            txtPieces.Size = new Size(51, 23);
            txtPieces.TabIndex = 6;
            txtPieces.Text = "0";
            txtPieces.TextAlign = HorizontalAlignment.Center;
            // 
            // ActivationFunctionControl
            // 
            AutoScaleDimensions = new SizeF(7F, 15F);
            AutoScaleMode = AutoScaleMode.Font;
            Controls.Add(grpPieces);
            Controls.Add(grpAxis);
            Controls.Add(grpAlpha);
            Controls.Add(cboActivationFunction);
            Controls.Add(label3);
            Name = "ActivationFunctionControl";
            Size = new Size(556, 60);
            grpAlpha.ResumeLayout(false);
            grpAlpha.PerformLayout();
            grpAxis.ResumeLayout(false);
            grpAxis.PerformLayout();
            grpPieces.ResumeLayout(false);
            grpPieces.PerformLayout();
            ResumeLayout(false);
            PerformLayout();
        }

        #endregion

        private ComboBox cboActivationFunction;
        private Label label3;
        private GroupBox grpAlpha;
        private GroupBox grpAxis;
        private GroupBox grpPieces;
        private TextBox txtPieces;
        private TextBox txtAlpha;
        private TextBox txtAxis;
    }
}
