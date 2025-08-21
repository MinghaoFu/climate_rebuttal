
CLAUDE.md

Overview

Chimera is a three-headed 2D State Space Model (SSM) designed for expressive and efficient multivariate time series modeling. It combines structured discretization, autoregressive dynamics, and 2D recurrence to model both temporal and inter-variate dependencies. Chimera supports classification, forecasting, and anomaly detection.

⸻

Table of Contents
	1.	Environment Setup
	2.	Data Format and Preprocessing
	3.	Model Architecture
	•	2D SSM Core
	•	Trend and Seasonal Modules
	•	Gating and Nonlinearity
	•	Closed-Loop Decoder (Forecasting)
	4.	Input and Output Specification
	5.	Loss Function
	6.	Training and Inference
	7.	Supported Tasks

⸻

Environment Setup

conda create -n chimera

Install dependencies:

pip install torch numpy pandas scikit-learn einops

(Optional) For acceleration:

pip install flash-attn


⸻

Data Format and Preprocessing

Expected Input Format
	•	Multivariate time series:
X \in \mathbb{R}^{N \times T \times D}
	•	N: number of variates
	•	T: number of time steps
	•	D: input feature dimension (usually 1)

Preprocessing Steps
	1.	Normalize each variate independently (z-score normalization).
	2.	For forecasting:
	•	Use sliding windows to construct input-output pairs.
	•	If horizon is H, extract:
\text{Input: } x_{t:T-H}, \quad \text{Target: } x_{T-H:T}
	3.	For classification:
	•	Prepare labeled sequences: (X_i, y_i)

⸻

Model Architecture

2D SSM Core

Each Chimera block implements bi-directional 2D recurrence:

Recurrence Form

Let h^{(1)}{v,t} encode time information and h^{(2)}{v,t} encode variate interactions.

\begin{aligned}
h^{(1)}{v,t+1} &= \bar{A}1 h^{(1)}{v,t} + \bar{A}2 h^{(2)}{v,t} + \bar{B}1 x{v,t+1} \\
h^{(2)}{v+1,t} &= \bar{A}3 h^{(1)}{v,t} + \bar{A}4 h^{(2)}{v,t} + \bar{B}2 x{v+1,t} \\
y_{v,t} &= C_1 h^{(1)}{v,t} + C_2 h^{(2)}{v,t}
\end{aligned}

Parameterization
	•	\bar{A}_1, \bar{A}_2: Companion matrix (lower-triangular with final column learned)
	•	\bar{A}_3, \bar{A}_4: Diagonal matrix
	•	\bar{B}_i, C_i: Learnable linear projections
	•	Discretization constants \Delta_1, \Delta_2 control temporal and variate resolution

⸻

Trend and Seasonal Modules

Chimera decomposes input into trend and seasonal signals:

for ℓ in range(L):
    X̂ = Trend2DSSM(X̃)
    X̃ = ReDiscretize(Seasonal2DSSM(X̃ - X̂))

	•	Trend2DSSM: Stacked 2D SSMs capturing long-term trends
	•	Seasonal2DSSM: Dedicated 2D SSM with adaptive \Delta_s to capture periodicity

⸻

Gating and Nonlinearity
	•	SwiGLU activation:
\text{SwiGLU}(x) = \text{Swish}(W_1 x) \odot (W_2 x)
Adds adaptive weighting across channels, improving dynamic filtering.

⸻

Closed-Loop Decoder (Forecasting)

To improve long-horizon prediction:

\begin{aligned}
y_{v,t} &= C_1 h^{(1)}{v,t} + C_2 h^{(2)}{v,t} \\
u_{v,t} &= D_1 h^{(1)}{v,t} + D_2 h^{(2)}{v,t}
\end{aligned}
	•	Output u_{v,t} is recursively fed into the model for autoregressive prediction.
	•	Separate linear layers D_1, D_2 ensure decoder behavior.

⸻

Input and Output Specification

Task	Input Shape	Output Shape
Forecasting	(N, T, D)	(N, H, D)
Classification	(N, T, D)	(C,)
Anomaly Detection	(N, T, D)	(N, T)


⸻

Loss Function

Forecasting
	•	Mean Squared Error (MSE):
\mathcal{L}{\text{MSE}} = \frac{1}{NHT} \sum{v,t} \left( \hat{x}{v,t} - x{v,t} \right)^2

Classification
	•	Cross-Entropy Loss over class logits.

Anomaly Detection
	•	Binary Cross-Entropy between predicted anomaly score and ground truth labels.

⸻

Training and Inference

Training

for epoch in range(num_epochs):
    for batch in dataloader:
        optimizer.zero_grad()
        output = model(batch['x'])
        loss = loss_fn(output, batch['y'])
        loss.backward()
        optimizer.step()

Use AdamW optimizer with learning rate warm-up and cosine decay.

Inference
	•	For forecasting: loop prediction over time using the decoder
	•	For classification: feed entire sequence and take the final output
	•	For anomaly detection: threshold the output or use auxiliary detector

⸻

Supported Tasks
	•	Long-term Forecasting (e.g., ETTm1, Weather, Exchange)
	•	Short-term Forecasting (e.g., M4 benchmark)
	•	Time Series Classification (e.g., PTB-XL, Speech commands)
	•	Multivariate Anomaly Detection (e.g., SMD, SMAP)
