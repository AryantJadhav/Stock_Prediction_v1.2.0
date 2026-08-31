# Transductive LSTM (T-LSTM) — Mathematical Design & Architecture

> **Branch:** C (Memory Branch)  
> **Primary References:**  
> - Zahra Karevan & Johan A. K. Suykens (2020), *"Transductive LSTM for time-series prediction: An application to weather forecasting"*, Neural Networks 125, pp. 1–9.  
> - Ali Peivandizadeh et al. (2024), *"Stock Market Prediction With Transductive Long Short-Term Memory and Social Media Sentiment Analysis"*, IEEE Access Vol 12, pp. 87110–87130.

---

## 1. The Transductive Learning Paradigm in Financial Time Series

Traditional machine learning and deep learning models operate under the **inductive learning** paradigm: they learn a global mapping function $f: \mathcal{X} \rightarrow \mathcal{Y}$ from an entire training dataset $\mathcal{D}_{train} = \{(x_i, y_i)\}_{i=1}^N$ to be applied indiscriminately across all future test queries $x_{test}$.

In volatile financial markets characterized by **non-stationary regime shifts** (e.g., bull trends, flash crashes, sideways consolidation, volatility spikes), a purely global inductive model often suffers because historical periods with market dynamics vastly different from the current environment receive equal weight in standard gradient updates.

**Transductive learning**, by contrast, conditions the model's memory retrieval directly on the **test/assessment point** $x_{assess}$ representing the current live market state. It prioritizes historical states that share high geometric and semantic similarity with the current regime.

---

## 2. Mathematical Formulation

### 2.1 Standard LSTM Encoder

For each timeframe $k \in \{1\text{m}, 3\text{m}, 5\text{m}, 15\text{m}, 45\text{m}, 1\text{h}, 1\text{d}\}$, a sequence of $T_k$ historical feature vectors $X^k = (x_1^k, x_2^k, \dots, x_{T_k}^k)$ is processed by an LSTM encoder:

$$\begin{aligned}
f_t^k &= \sigma(W_f^k [h_{t-1}^k, x_t^k] + b_f^k) \\
i_t^k &= \sigma(W_i^k [h_{t-1}^k, x_t^k] + b_i^k) \\
\tilde{c}_t^k &= \tanh(W_c^k [h_{t-1}^k, x_t^k] + b_c^k) \\
c_t^k &= f_t^k \odot c_{t-1}^k + i_t^k \odot \tilde{c}_t^k \\
o_t^k &= \sigma(W_o^k [h_{t-1}^k, x_t^k] + b_o^k) \\
h_t^k &= o_t^k \odot \tanh(c_t^k)
\end{aligned}$$

This yields a temporal hidden-state trajectory $H^k = \{h_1^k, h_2^k, \dots, h_{T_k}^k\} \subset \mathbb{R}^{d_h}$.

### 2.2 Assessment Point Definition

At prediction timestamp $T$, the assessment point feature vector $x_{assess}$ is constructed by concatenating the latest completed feature vectors across all 7 locked timeframes:

$$x_{assess} = \left[ x_{T_{1\text{m}}}^{1\text{m}} \,\|\, x_{T_{3\text{m}}}^{3\text{m}} \,\|\, x_{T_{5\text{m}}}^{5\text{m}} \,\|\, x_{T_{15\text{m}}}^{15\text{m}} \,\|\, x_{T_{45\text{m}}}^{45\text{m}} \,\|\, x_{T_{1\text{h}}}^{1\text{h}} \,\|\, x_{T_{1\text{d}}}^{1\text{d}} \right] \in \mathbb{R}^{7 \times d_{feat}}$$

### 2.3 Transductive Cosine-Similarity Memory Re-Weighting

Rather than computing unconstrained key-query dot products (which can destabilize during non-stationary shifts), the transductive memory maps both historical states $h_t^k$ and assessment vector $x_{assess}$ into a shared normalized projection space:

$$z_t^k = W_h h_t^k \in \mathbb{R}^{d_{proj}}, \quad z_{assess} = W_a x_{assess} \in \mathbb{R}^{d_{proj}}$$

The **cosine similarity** between each historical timestep $t$ and the current assessment point is:

$$S(h_t^k, x_{assess}) = \frac{z_t^k \cdot z_{assess}}{\|z_t^k\|_2 \|z_{assess}\|_2} \in [-1, 1]$$

The transductive sample weights $\alpha_t^k$ are computed using the **locality parameter** $\eta > 0$:

$$\alpha_t^k = \frac{\exp\left(\eta \cdot S(h_t^k, x_{assess})\right)}{\sum_{j=1}^{T_k} \exp\left(\eta \cdot S(h_j^k, x_{assess})\right)}$$

- When $\eta = 0$: $\alpha_t^k = \frac{1}{T_k}$ (Uniform temporal average).
- When $\eta > 0$: Exponentially emphasizes historical states whose structural market regime closely matches the current assessment point.
- Default: $\eta = 10.0$.

The timeframe memory representation $m^k$ is the weighted sum:

$$m^k = \sum_{t=1}^{T_k} \alpha_t^k h_t^k \in \mathbb{R}^{d_h}$$

---

## 3. Multi-Timeframe Gated Fusion

The 7 timeframe memory vectors are concatenated:

$$M = \left[ m^{1\text{m}} \,\|\, m^{3\text{m}} \,\|\, m^{5\text{m}} \,\|\, m^{15\text{m}} \,\|\, m^{45\text{m}} \,\|\, m^{1\text{h}} \,\|\, m^{1\text{d}} \right] \in \mathbb{R}^{7 d_h}$$

A learnable gating layer dynamically determines the relative importance of micro-frequency (1m..15m) vs macro-frequency (45m..1d) regimes:

$$\begin{aligned}
H_{trans} &= \text{GELU}(\text{LayerNorm}(W_m M + b_m)) \\
G &= \sigma(W_g M + b_g) \in (0, 1)^{d_{fusion}} \\
H_{fused} &= H_{trans} \odot G
\end{aligned}$$

---

## 4. Prediction Head & Loss Objective

The fused representation feeds into a multi-layer MLP predicting 5-day forward return $\hat{R}_{5d}$ and auxiliary directional classification logits $\hat{D} \in \mathbb{R}^3$:

$$\hat{R}_{5d} = \text{MLP}_{ret}(H_{fused}) \in \mathbb{R}$$

$$\hat{D} = \text{MLP}_{dir}(H_{fused}) \in \mathbb{R}^3$$

### Loss Function
$$\mathcal{L} = \mathcal{L}_{Huber}(\hat{R}_{5d}, R_{5d}) + \lambda_{dir} \mathcal{L}_{CE}(\hat{D}, D_{true})$$

Where $\mathcal{L}_{Huber}$ with $\delta = 0.01$ provides robustness against fat-tailed financial return spikes, and $\lambda_{dir} = 0.2$.
