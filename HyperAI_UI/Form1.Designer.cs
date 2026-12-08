namespace HyperAI_UI
{
    partial class Form1
    {
        /// <summary>
        ///  Required designer variable.
        /// </summary>
        private System.ComponentModel.IContainer components = null;

        /// <summary>
        ///  Clean up any resources being used.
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

        #region Windows Form Designer generated code

        /// <summary>
        ///  Required method for Designer support - do not modify
        ///  the contents of this method with the code editor.
        /// </summary>
        private void InitializeComponent()
        {
            btnTrain = new Button();
            txtResult = new TextBox();
            prgBatchs = new ProgressBar();
            txtLivePreview = new TextBox();
            prgEpochs = new ProgressBar();
            tbc = new TabControl();
            tbLivePreview = new TabPage();
            tpResult = new TabPage();
            tbLogs = new TabPage();
            txtlogs = new TextBox();
            tpTrace = new TabPage();
            txtTrace = new TextBox();
            tabPage5 = new TabPage();
            tabPage6 = new TabPage();
            tabPage7 = new TabPage();
            btnStop = new Button();
            rdbXor = new RadioButton();
            rdbSpiral = new RadioButton();
            tbc.SuspendLayout();
            tbLivePreview.SuspendLayout();
            tpResult.SuspendLayout();
            tbLogs.SuspendLayout();
            tpTrace.SuspendLayout();
            SuspendLayout();
            // 
            // btnTrain
            // 
            btnTrain.Location = new Point(12, 12);
            btnTrain.Name = "btnTrain";
            btnTrain.Size = new Size(152, 23);
            btnTrain.TabIndex = 0;
            btnTrain.Text = "Start Train";
            btnTrain.UseVisualStyleBackColor = true;
            btnTrain.Click += btnGo_Click;
            // 
            // txtResult
            // 
            txtResult.Dock = DockStyle.Fill;
            txtResult.Location = new Point(3, 3);
            txtResult.Multiline = true;
            txtResult.Name = "txtResult";
            txtResult.ScrollBars = ScrollBars.Both;
            txtResult.Size = new Size(1472, 724);
            txtResult.TabIndex = 1;
            txtResult.WordWrap = false;
            // 
            // prgBatchs
            // 
            prgBatchs.Location = new Point(220, 59);
            prgBatchs.Name = "prgBatchs";
            prgBatchs.Size = new Size(556, 23);
            prgBatchs.TabIndex = 2;
            // 
            // txtLivePreview
            // 
            txtLivePreview.Dock = DockStyle.Fill;
            txtLivePreview.Location = new Point(3, 3);
            txtLivePreview.Multiline = true;
            txtLivePreview.Name = "txtLivePreview";
            txtLivePreview.ScrollBars = ScrollBars.Both;
            txtLivePreview.Size = new Size(1472, 724);
            txtLivePreview.TabIndex = 1;
            txtLivePreview.WordWrap = false;
            // 
            // prgEpochs
            // 
            prgEpochs.Location = new Point(220, 30);
            prgEpochs.Name = "prgEpochs";
            prgEpochs.Size = new Size(556, 23);
            prgEpochs.TabIndex = 2;
            // 
            // tbc
            // 
            tbc.Controls.Add(tbLivePreview);
            tbc.Controls.Add(tpResult);
            tbc.Controls.Add(tbLogs);
            tbc.Controls.Add(tpTrace);
            tbc.Controls.Add(tabPage5);
            tbc.Controls.Add(tabPage6);
            tbc.Controls.Add(tabPage7);
            tbc.Dock = DockStyle.Bottom;
            tbc.Location = new Point(0, 140);
            tbc.Name = "tbc";
            tbc.SelectedIndex = 0;
            tbc.Size = new Size(1486, 758);
            tbc.TabIndex = 3;
            // 
            // tbLivePreview
            // 
            tbLivePreview.Controls.Add(txtLivePreview);
            tbLivePreview.Location = new Point(4, 24);
            tbLivePreview.Name = "tbLivePreview";
            tbLivePreview.Padding = new Padding(3);
            tbLivePreview.Size = new Size(1478, 730);
            tbLivePreview.TabIndex = 1;
            tbLivePreview.Text = "Live Preview";
            tbLivePreview.UseVisualStyleBackColor = true;
            // 
            // tpResult
            // 
            tpResult.Controls.Add(txtResult);
            tpResult.Location = new Point(4, 24);
            tpResult.Name = "tpResult";
            tpResult.Padding = new Padding(3);
            tpResult.Size = new Size(1478, 730);
            tpResult.TabIndex = 0;
            tpResult.Text = "Result";
            tpResult.UseVisualStyleBackColor = true;
            // 
            // tbLogs
            // 
            tbLogs.Controls.Add(txtlogs);
            tbLogs.Location = new Point(4, 24);
            tbLogs.Name = "tbLogs";
            tbLogs.Padding = new Padding(3);
            tbLogs.Size = new Size(1478, 730);
            tbLogs.TabIndex = 2;
            tbLogs.Text = "Logs";
            tbLogs.UseVisualStyleBackColor = true;
            // 
            // txtlogs
            // 
            txtlogs.Dock = DockStyle.Fill;
            txtlogs.Location = new Point(3, 3);
            txtlogs.Multiline = true;
            txtlogs.Name = "txtlogs";
            txtlogs.ScrollBars = ScrollBars.Both;
            txtlogs.Size = new Size(1472, 724);
            txtlogs.TabIndex = 2;
            txtlogs.WordWrap = false;
            // 
            // tpTrace
            // 
            tpTrace.Controls.Add(txtTrace);
            tpTrace.Location = new Point(4, 24);
            tpTrace.Name = "tpTrace";
            tpTrace.Padding = new Padding(3);
            tpTrace.Size = new Size(1478, 730);
            tpTrace.TabIndex = 3;
            tpTrace.Text = "Trace";
            tpTrace.UseVisualStyleBackColor = true;
            // 
            // txtTrace
            // 
            txtTrace.Dock = DockStyle.Fill;
            txtTrace.Location = new Point(3, 3);
            txtTrace.Multiline = true;
            txtTrace.Name = "txtTrace";
            txtTrace.ScrollBars = ScrollBars.Both;
            txtTrace.Size = new Size(1472, 724);
            txtTrace.TabIndex = 3;
            txtTrace.WordWrap = false;
            // 
            // tabPage5
            // 
            tabPage5.Location = new Point(4, 24);
            tabPage5.Name = "tabPage5";
            tabPage5.Padding = new Padding(3);
            tabPage5.Size = new Size(1478, 730);
            tabPage5.TabIndex = 4;
            tabPage5.Text = "tabPage5";
            tabPage5.UseVisualStyleBackColor = true;
            // 
            // tabPage6
            // 
            tabPage6.Location = new Point(4, 24);
            tabPage6.Name = "tabPage6";
            tabPage6.Padding = new Padding(3);
            tabPage6.Size = new Size(1478, 730);
            tabPage6.TabIndex = 5;
            tabPage6.Text = "tabPage6";
            tabPage6.UseVisualStyleBackColor = true;
            // 
            // tabPage7
            // 
            tabPage7.Location = new Point(4, 24);
            tabPage7.Name = "tabPage7";
            tabPage7.Padding = new Padding(3);
            tabPage7.Size = new Size(1478, 730);
            tabPage7.TabIndex = 6;
            tabPage7.Text = "tabPage7";
            tabPage7.UseVisualStyleBackColor = true;
            // 
            // btnStop
            // 
            btnStop.Location = new Point(12, 41);
            btnStop.Name = "btnStop";
            btnStop.Size = new Size(152, 23);
            btnStop.TabIndex = 4;
            btnStop.Text = "Stop Train";
            btnStop.UseVisualStyleBackColor = true;
            btnStop.Click += btnStop_Click;
            // 
            // rdbXor
            // 
            rdbXor.AutoSize = true;
            rdbXor.Checked = true;
            rdbXor.Location = new Point(873, 27);
            rdbXor.Name = "rdbXor";
            rdbXor.Size = new Size(43, 19);
            rdbXor.TabIndex = 5;
            rdbXor.TabStop = true;
            rdbXor.Text = "Xor";
            rdbXor.UseVisualStyleBackColor = true;
            // 
            // rdbSpiral
            // 
            rdbSpiral.AutoSize = true;
            rdbSpiral.Location = new Point(922, 27);
            rdbSpiral.Name = "rdbSpiral";
            rdbSpiral.Size = new Size(54, 19);
            rdbSpiral.TabIndex = 5;
            rdbSpiral.Text = "Spiral";
            rdbSpiral.UseVisualStyleBackColor = true;
            // 
            // Form1
            // 
            AutoScaleDimensions = new SizeF(7F, 15F);
            AutoScaleMode = AutoScaleMode.Font;
            ClientSize = new Size(1486, 898);
            Controls.Add(rdbSpiral);
            Controls.Add(rdbXor);
            Controls.Add(btnStop);
            Controls.Add(tbc);
            Controls.Add(prgEpochs);
            Controls.Add(prgBatchs);
            Controls.Add(btnTrain);
            Name = "Form1";
            Text = "Form1";
            tbc.ResumeLayout(false);
            tbLivePreview.ResumeLayout(false);
            tbLivePreview.PerformLayout();
            tpResult.ResumeLayout(false);
            tpResult.PerformLayout();
            tbLogs.ResumeLayout(false);
            tbLogs.PerformLayout();
            tpTrace.ResumeLayout(false);
            tpTrace.PerformLayout();
            ResumeLayout(false);
            PerformLayout();
        }

        #endregion

        private Button btnTrain;
        private TextBox txtResult;
        private ProgressBar prgBatchs;
        private TextBox txtLivePreview;
        private ProgressBar prgEpochs;
        private TabControl tbc;
        private TabPage tpResult;
        private TabPage tbLivePreview;
        private TabPage tbLogs;
        private TabPage tpTrace;
        private TabPage tabPage5;
        private TabPage tabPage6;
        private TabPage tabPage7;
        private TextBox txtlogs;
        private TextBox txtTrace;
        private Button btnStop;
        private RadioButton rdbXor;
        private RadioButton rdbSpiral;
    }
}
