# Tactical Branch — Institutional Redesign
### Market Structure Vision Model for NSE/BSE
*Architecture review · no code · calibrated to RTX 3050 6GB and 1-minute OHLCV*

---

## 0. Executive summary — and three disagreements

Before the design, three positions I hold that contradict parts of the brief. You asked for hedge-fund-level thinking; that has to include telling you where the premise is weak.

### 0.1 The image paradigm is probably not what made your model work

Your own numbers are the strongest evidence available, and they point away from vision.

| Model (AXISBANK, 15m) | Macro F1 |
|---|---|
| CNN over GAF, global average pooling | 0.340 |
| + spatial attention pooling | — |
| + **GRU over the raw sequence** (HCLA) | **0.5015** |

The jump came when you added a recurrent stream over the *raw normalised bars*. The GAF was present the whole time. The most parsimonious explanation is that **the sequence stream did the work and the GAF contributed little.**

This matters because GAF is expensive: 6 channels × 60 × 60 × 2 bytes = 43 KB per sample, versus 1.2 KB for the sequence. You are paying a **36× storage and bandwidth premium** for a representation that may be redundant.

> **First recommendation: run the ablation before building anything.** Train three variants — GAF only, sequence only, both — with everything else identical. If sequence-only is within noise of both, delete the GAF path. That single experiment is worth more than the rest of this document.

There is literature on both sides. Wang & Oates (2015) introduced GAF/MTF and showed CNNs on imaged series beating contemporaneous baselines on UCR datasets. But Zeng et al. (2023), *Are Transformers Effective for Time Series Forecasting?*, showed a **single linear layer** (DLinear) beating a generation of elaborate architectures on long-horizon forecasting. The field's honest position is that representation cleverness rarely survives contact with a well-tuned simple baseline.

### 0.2 Several requested features are not computable from your data

Stated plainly so no one builds a head that cannot be trained:

| Requested | Requires | Status with 1-min OHLCV |
|---|---|---|
| Delta volume | Tick data with aggressor flag | **Impossible** |
| Bid-ask imbalance | L2 order book | **Impossible** |
| Order flow footprint | Tick-by-tick | **Impossible** |
| Volume profile | Tick or fine intraday | Approximable at 1-min resolution, coarse |
| Liquidity grab / stop hunt | Inferable from price+volume only as a heuristic | Proxy only |
| Market maker behaviour | Not observable | Not a learnable target |

Sharekhan's WebSocket may expose best bid/ask. If it does, capturing it is the single highest-value data upgrade available to you — Sirignano & Cont (2019) demonstrated *universal* price-formation features learnable from order book data across instruments, which is a stronger empirical result than anything in the chart-pattern literature.

### 0.3 Smart Money Concepts are a folk taxonomy, not established science

Order blocks, fair value gaps, breaker blocks and the rest have no peer-reviewed evidence base. That does not make them useless — they are compact descriptions of real microstructure phenomena (imbalance, liquidity voids, stop clustering). But they must be treated as **hypotheses to be tested**, not features to be trusted.

The correct engineering stance: define each one as a transparent geometric rule, emit it as a *label with a measured base rate*, and let the multi-task loss discover whether it carries signal. Section 4 does this. Any SMC head that does not beat its own base rate should be deleted rather than defended.

---

## 1. Market Structure Detection

### 1.1 The primitive: fractal swing points

Everything in market structure reduces to correctly identified swings. Get this wrong and every downstream label is noise.

**Williams fractal (order *k*):**

```
SwingHigh(i)  ⟺  H[i] > H[i±j]  for all j ∈ [1, k]
SwingLow(i)   ⟺  L[i] < L[i±j]  for all j ∈ [1, k]
```

Two problems with the naive form:

1. **It is not causal.** Confirmation needs *k* future bars. A swing at bar *i* is only known at *i+k*. Any feature using it must be lagged by *k*, or you have lookahead leakage. This is the single most common bug in retail structure code.
2. **It is scale-arbitrary.** *k*=2 and *k*=10 produce different structures, both valid at different horizons.

**Fix — ATR-normalised multi-scale fractals.** Compute swings at *k* ∈ {2, 5, 10, 20} and require prominence:

```
prominence(i) = |H[i] − max(H[i−k:i+k] excluding i)| / ATR[i]
retain swing ⟺ prominence ≥ τ        τ ≈ 0.5–1.0
```

ATR normalisation makes swings comparable across symbols and volatility regimes — the same reason your tactical features are ratios rather than prices.

### 1.2 Structure labels from the swing sequence

Let the confirmed swing sequence be `S = [(t₁, p₁, type₁), …]`. Then:

```
HH  ⟺  typeᵢ = HIGH ∧ pᵢ > p(last HIGH)
HL  ⟺  typeᵢ = LOW  ∧ pᵢ > p(last LOW)
LH  ⟺  typeᵢ = HIGH ∧ pᵢ < p(last HIGH)
LL  ⟺  typeᵢ = LOW  ∧ pᵢ < p(last LOW)
```

**Break of Structure (BOS)** — continuation. In an uptrend (HH/HL alternating), BOS occurs when close exceeds the last swing high:

```
BOS_up(t) ⟺ C[t] > p(last swing HIGH) ∧ regime = UPTREND
```

**Change of Character (CHOCH)** — the first break *against* the prevailing structure:

```
CHOCH_down(t) ⟺ C[t] < p(last swing LOW) ∧ regime = UPTREND
```

The distinction is entirely about the prior regime, which is why regime must be computed first and why CHOCH is fragile — it inherits every error in regime estimation.

### 1.3 Regime as a latent state, not a rule

Rule-based regime labels are brittle. The principled treatment is a **Hidden Markov Model** or **Markov-switching** model over returns:

```
r_t | s_t = k  ~  N(μ_k, σ_k²)
P(s_t = j | s_{t−1} = i) = A_ij
```

with K = 3 or 4 states, fitted per symbol or pooled. States emerge as roughly {trending-up, trending-down, ranging-quiet, ranging-volatile}. The posterior `P(s_t | r_{1:t})` is a *soft* regime label — far better as a training target than a hard rule, because it carries uncertainty.

**Causality constraint:** use the *filtered* posterior `P(s_t | r_{1:t})`, never the *smoothed* posterior `P(s_t | r_{1:T})`. The smoothed version uses the whole series and is pure lookahead. This is a second very common leak.

### 1.4 Trend strength, compression, expansion

| Quantity | Definition | Interpretation |
|---|---|---|
| Trend strength | ADX, or \|OLS slope\| / stderr(slope) over window | t-statistic of the trend |
| Efficiency ratio | \|C_t − C_{t−n}\| / Σ\|C_i − C_{i−1}\| | 1 = pure trend, 0 = pure noise |
| Compression | ATR_short / ATR_long | < 0.7 ⇒ squeeze |
| Expansion | same ratio > 1.3 | volatility breakout |
| Hurst exponent | R/S or DFA over window | > 0.5 trending, < 0.5 mean-reverting |

Kaufman's **efficiency ratio** is the most under-used of these and the cheapest. It is the cleanest single scalar separating "trend" from "chop", and it is what your `range_expansion` feature is gesturing at.

### 1.5 Support/resistance as density estimation, not lines

Retail draws lines. The correct formulation is a **1-D kernel density over price, weighted by volume and recency**:

```
ρ(p) = Σᵢ  wᵢ · K_h(p − pᵢ)
wᵢ = volumeᵢ · exp(−λ (t_now − tᵢ))       λ = decay
K_h = Gaussian kernel, bandwidth h ∝ ATR
```

Local maxima of ρ are levels; the value of ρ at a maximum is the level's *strength*. This gives you:

- **Support/resistance confidence** directly (Part 8) as normalised ρ
- **Volume profile** as the same object (Part 5) — POC is argmax ρ, value area is the HDI containing 70% of mass
- **Dynamic S/R** by making the kernel time-varying, or simply using MA/VWAP bands

One object serves three requested outputs. That is a good sign the formulation is right.

### 1.6 Trendlines and channels — Hough transform

This is where computer vision genuinely earns its place, unlike GAF.

Treat confirmed swing points as a sparse point cloud in (time, price). A **Hough transform** finds collinear subsets:

```
each point (t, p) → sinusoid in (θ, r) parameter space
r = t cos θ + p sin θ
peaks in accumulator ⇒ lines through many points
```

RANSAC is the practical alternative: sample pairs, count inliers within ε·ATR, keep high-consensus lines. A **channel** is two near-parallel lines (|θ₁ − θ₂| < δ) bounding price. A **triangle** is two converging lines (θ₁, θ₂ of opposite sign, intersecting ahead of the current bar).

This converts most of Part 3's pattern zoo into *geometric predicates over fitted lines* rather than image classification — cheaper, interpretable, and label-free.

---

## 2. Candlestick Recognition

### 2.1 Do not learn these. Compute them.

Candlestick patterns are **closed-form functions of OHLC**. There is no perceptual ambiguity to resolve. Training a network to detect a hammer is like training one to detect even numbers — it will work, imperfectly, at enormous cost, to reproduce a rule you could have written in four lines.

**Correct role: they are INPUTS and auxiliary LABELS, never the primary output.**

### 2.2 Canonical definitions (ATR-normalised)

Let `B = |C − O|` (body), `U = H − max(O,C)` (upper wick), `L = min(O,C) − W` (lower wick), `R = H − L` (range).

| Pattern | Condition |
|---|---|
| Doji | B / R < 0.1 |
| Dragonfly Doji | B/R < 0.1 ∧ U/R < 0.1 ∧ L/R > 0.6 |
| Gravestone Doji | B/R < 0.1 ∧ L/R < 0.1 ∧ U/R > 0.6 |
| Long-legged Doji | B/R < 0.1 ∧ U/R > 0.3 ∧ L/R > 0.3 |
| Hammer | L ≥ 2B ∧ U ≤ 0.3B ∧ prior downtrend |
| Inverted Hammer | U ≥ 2B ∧ L ≤ 0.3B ∧ prior downtrend |
| Shooting Star | U ≥ 2B ∧ L ≤ 0.3B ∧ prior uptrend |
| Marubozu | B/R > 0.9 |
| Spinning Top | B/R < 0.3 ∧ U/R > 0.25 ∧ L/R > 0.25 |
| Bullish Engulfing | C₂>O₂ ∧ C₁<O₁ ∧ O₂≤C₁ ∧ C₂≥O₁ |
| Bearish Engulfing | mirror |
| Harami | B₂ < B₁ ∧ body₂ ⊂ body₁ |
| Inside Bar | H₂ < H₁ ∧ L₂ > L₁ |
| Outside Bar | H₂ > H₁ ∧ L₂ < L₁ |
| Piercing | C₁<O₁ ∧ O₂<L₁ ∧ C₂ > (O₁+C₁)/2 ∧ C₂ < O₁ |
| Dark Cloud | mirror |
| Morning Star | large red, small body gapping down, large green closing > midpoint of bar 1 |
| Evening Star | mirror |
| Three White Soldiers | 3 consecutive green, each C > prior C, small upper wicks |
| Three Black Crows | mirror |

**Critical:** hammer, shooting star, morning star and evening star are *context-dependent*. A hammer in an uptrend is not a hammer. The trend precondition must come from §1, and must be causal.

### 2.3 Confidence, properly

Do not emit binary flags. Emit **graded membership**, which preserves information a threshold destroys:

```
μ_hammer = σ(α₁ (L/B − 2))  ·  σ(α₂ (0.3 − U/B))  ·  σ(α₃ (−trend_z))
```

A product of logistic terms — a soft AND. Each term saturates, so a bar that barely qualifies gets low membership and a textbook example gets ≈1.

**Then calibrate against outcomes.** For each pattern, measure the empirical forward-return distribution conditional on membership. Most classical patterns will show *no* edge — Bulkowski's encyclopedic statistics suggest the majority are near-random after costs. That measurement is the deliverable, not the detection.

---

## 3. Chart Pattern Detection

### 3.1 Three approaches, ranked

| Approach | Mechanism | Verdict |
|---|---|---|
| **Geometric / symbolic** | Predicates over swing sequence + fitted lines (§1.6) | **Best** — interpretable, label-free, cheap |
| **Sequence model over swings** | Transformer over swing tokens, not bars | **Strong second** — learns fuzzy variants |
| Vision model over rendered chart | CNN/ViT on candlestick images | Expensive, weakest, poor sample efficiency |

Vision is last because it must relearn scale, rotation and translation invariance that the geometric approach gets for free.

### 3.2 Geometric definitions over swing sequence

With swings `S = [(t, p, type)]` and tolerance ε (in ATR units):

```
Double Top       H₁ ≈ H₂ (|H₁−H₂| < ε), L between, breakdown < L
Triple Top       H₁ ≈ H₂ ≈ H₃ with two intervening lows
Head & Shoulders H₂ > H₁, H₂ > H₃, H₁ ≈ H₃, neckline through the two lows
Inverse H&S      mirror
Ascending Tri    highs flat (|slope| < δ), lows rising (slope > δ)
Descending Tri   highs falling, lows flat
Symmetrical Tri  highs falling, lows rising, converging
Rising Wedge     both rising, converging (slope_low > slope_high)
Falling Wedge    both falling, converging
Rectangle        both flat
Broadening       diverging (opposite of triangle)
Diamond          broadening then narrowing — two phases
Bull Flag        strong impulse, then counter-trend channel of ≤ 0.382 retrace
Pennant          impulse then small symmetrical triangle
Cup & Handle     smooth U (fit parabola, R² > 0.8), then shallow pullback
Rounded Bottom   parabola fit, no handle
Island Reversal  gap in, gap out, opposite direction
```

**Gaps** need care on Indian equities: NSE has no overnight continuous session, so *every* daily bar boundary is a gap. Only intraday gaps (rare, from circuit moves or halts) are informative. Define gap relative to the *previous close within the same session*.

### 3.3 The swing-token transformer — the interesting idea

Instead of a transformer over 60 bars, run one over the **last N swing points**, each tokenised as:

```
token_i = [ Δt_i/T,  Δp_i/ATR,  type_i,  volume_ratio_i,  prominence_i ]
```

This is a 10–20× sequence-length reduction with almost no information loss for structural purposes. A head-and-shoulders is 5 tokens. A transformer over 20 swing tokens is trivially cheap on a 3050 and can attend across *months* of structure, where a bar-level model of the same cost sees an hour.

This is, in my view, **the single strongest architectural idea in this document**. It is also close to how a discretionary trader actually reads a chart — not bar by bar, but pivot to pivot.

### 3.4 Graph representation

Swings as nodes, edges by temporal adjacency, price proximity (|pᵢ − pⱼ| < ε·ATR), and trendline membership. A GNN then learns patterns as *subgraph motifs*: a double top is two nodes with a price-proximity edge and a lower node between them.

Elegant, and genuinely suited to equal-highs / liquidity-pool detection (§4). But given your constraints I would defer it — the swing transformer captures most of the benefit at a fraction of the engineering cost.

---

## 4. Smart Money Concepts

Treated as **testable geometric hypotheses**. Each definition below is transparent; each must be validated against forward returns before being trusted.

### 4.1 Definitions

**Fair Value Gap (FVG)** — the cleanest and most defensible. A three-bar imbalance where the middle bar's move leaves an untraded price band:

```
Bullish FVG ⟺ L[i+1] > H[i−1]
gap zone = [H[i−1], L[i+1]]
```

Physically real: it marks a price range that saw no two-sided trade, so resting orders are likely unfilled there. Mean-reversion into the gap is a genuinely testable hypothesis.

**Order Block** — the last opposite-colour candle before an impulsive move:

```
OB_bullish(i) ⟺ C[i] < O[i]                        (down candle)
              ∧ (C[i+n] − C[i]) / ATR > θ          (impulse follows)
              ∧ no lower low in (i, i+n]
zone = [L[i], H[i]]
```

**Breaker Block** — an order block that failed and was traded through; the zone flips polarity.

**Mitigation Block** — an order block that price has returned to and partially filled.

**Liquidity Pool / Equal Highs** — cluster of swing highs within ε·ATR:

```
EQH ⟺ |Hᵢ − Hⱼ| < ε·ATR,  i ≠ j,  both confirmed swings
liquidity_score = count × Σ volume at those bars
```

**Liquidity Grab / Stop Hunt** — the operational definition, and the most testable SMC claim:

```
sweep(t) ⟺ H[t] > EQH_level          (takes out the highs)
         ∧ C[t] < EQH_level          (closes back below)
         ∧ volume[t] > 1.5 × MA(volume)
```

**Premium / Discount** — position within the current dealing range:

```
equilibrium = (range_high + range_low) / 2
premium  ⟺ C > equilibrium
position = (C − range_low) / (range_high − range_low)   ∈ [0,1]
```

Emit the continuous `position`, not the binary — the threshold destroys information.

### 4.2 The validation protocol that must accompany them

For each construct, before it enters the model:

1. Compute base rate of the forward-return sign unconditionally
2. Compute it conditional on the construct firing
3. Test the difference with a **stationary bootstrap** (Politis & Romano) — not a t-test, because returns are autocorrelated and heteroskedastic
4. Correct for multiple testing across all constructs (Benjamini–Hochberg)
5. Report effect size in ATR units, net of estimated costs

Constructs that fail get deleted. I would expect **FVG and liquidity sweeps to survive**, and order blocks / breaker blocks to be marginal, on the grounds that the former have a microstructural mechanism and the latter are largely post-hoc chart reading. That expectation should be tested rather than believed.

---

## 5. Volume Analysis

### 5.1 What is computable from 1-minute OHLCV

| Feature | Definition | Feasible |
|---|---|---|
| Volume spike | V_t / MA_n(V) > θ | Yes |
| Volume climax | spike ∧ range expansion ∧ at structural extreme | Yes |
| Volume dry-up | V_t / MA_n(V) < 0.5, sustained | Yes |
| Volume divergence | corr(price swings, volume at swings) < 0 | Yes |
| Volume confirmation | breakout ∧ V > θ·MA(V) | Yes |
| VWAP interaction | (C − VWAP) / σ_VWAP, band touches | Yes |
| Volume profile / POC | KDE over price weighted by volume (§1.5) | **Approximate** — 1-min resolution |
| Delta volume | requires aggressor side | **No** |
| Bid-ask imbalance | requires L2 | **No** |

### 5.2 Proxies for the impossible ones

If you will not have tick data, the honest substitutes:

**Tick-rule delta proxy** (Lee–Ready style, degraded to bar level):

```
delta_proxy_t = V_t · sign(C_t − C_{t−1})
```

Crude — it assigns the whole bar's volume to the direction of the close. Better within a bar:

```
close_location_value = ((C−L) − (H−C)) / (H−L)     ∈ [−1, 1]
delta_proxy_t = V_t · CLV_t
```

This is the Accumulation/Distribution formulation and is the best available from OHLCV. **Label it a proxy in the feature name** so nobody later mistakes it for measured order flow.

### 5.3 VWAP — the one institutions actually use

Session-anchored VWAP with standard deviation bands is the single most important volume-derived level in intraday equity trading, because it is the execution benchmark large orders are measured against. Include:

```
VWAP_t = Σ(P_i V_i) / Σ V_i          (P = typical price, session-anchored)
z_t = (C_t − VWAP_t) / σ_t
```

plus distance to ±1σ, ±2σ bands, and time-since-last-cross.

---

## 6. Image Representations — Comparative Analysis

For a 60-bar window, per sample, float16:

| Representation | Shape | Bytes | Information preserved | Complexity | Verdict |
|---|---|---|---|---|---|
| **Raw sequence** | 60×5 | 600 | Everything | O(n) | **Baseline to beat** |
| GAF (GASF+GADF) | 2×60×60 | 14 KB | Pairwise angular correlation; **not invertible** | O(n²) | Redundant with sequence |
| GAF 6-channel (yours) | 6×60×60 | 43 KB | As above ×3 signals | O(n²) | Expensive |
| Markov Transition Field | 60×60 | 7 KB | Transition probabilities between quantile bins | O(n²) | Complements GAF |
| Recurrence Plot | 60×60 | 7 KB | R_ij = 1[‖x_i − x_j‖ < ε]; recurrence structure | O(n²) | Good for regime |
| RQA scalars | ~8 | 16 | Determinism, laminarity, entropy, trapping time | O(n²) once | **Excellent value** |
| Candlestick render | 3×224×224 | 300 KB | What a human sees; wastes ~95% on background | O(HW) | Poor ratio |
| Heikin-Ashi render | 3×224×224 | 300 KB | Smoothed; loses true OHLC | O(HW) | Poor |
| OHLC heatmap | 4×60×n_bins | ~30 KB | Price occupancy | O(n·bins) | Niche |
| Volume heatmap | 60×n_bins | 7 KB | Volume-at-price over time | O(n·bins) | **Useful** — volume profile evolution |
| Spectrogram (STFT) | F×T | ~10 KB | Frequency content over time | O(n log n) | Cycle detection |
| CWT scalogram | S×T | ~30 KB | Multi-scale, better time-frequency localisation than STFT | O(n² ) or O(n log n) | **Good** — natural multi-timeframe |

### 6.1 The key theoretical point

**GAF is not invertible and is not information-preserving.** It encodes `cos(φᵢ + φⱼ)` from a rescaled series — the rescaling is min-max within window, so absolute level is lost, and the polar encoding is many-to-one. You cannot reconstruct the bars.

The sequence, by contrast, is the complete information. **Anything a model learns from GAF is in principle learnable from the sequence.** The argument for GAF is purely inductive-bias: it presents pairwise relations in a form 2-D convolution handles well. That is a real but modest benefit, and it costs 36× the storage.

### 6.2 My recommendation

Keep **RQA scalars** (8 numbers, enormous value/byte), the **volume heatmap** (60×32, genuinely new information), and optionally a **CWT scalogram** for multi-scale. Drop full GAF unless the ablation in §0.1 defends it.

---

## 7. Model Architecture

### 7.1 Design constraints

- 6 GB VRAM ⇒ ~15–25M parameters at batch 64–128 with mixed precision
- Inference must fit within a bar interval (3 min worst case) for 519 symbols
- Interpretability is a requirement, not a luxury — an unexplainable signal will not be traded

### 7.2 Full architecture

```
                          INPUT LAYER
  ┌────────────────┬──────────────────┬────────────────────┐
  │ Bar sequence   │ Swing sequence   │ Static context     │
  │ 60 × 9         │ 20 × 5           │ symbol, sector,    │
  │ OHLC ratios,   │ Δt, Δp/ATR,      │ index membership,  │
  │ volume, CLV,   │ type, vol ratio, │ market cap bucket, │
  │ RSI, ATR, VWAP │ prominence       │ time of day        │
  └────────┬───────┴────────┬─────────┴─────────┬──────────┘
           │                │                   │
  ┌────────▼───────┐ ┌──────▼──────────┐ ┌──────▼────────┐
  │  PATCH-TST     │ │ SWING           │ │  EMBEDDINGS   │
  │  ENCODER       │ │ TRANSFORMER     │ │  16/8/8/4 dim │
  │                │ │                 │ │               │
  │ patch len 8    │ │ 4 layers        │ └──────┬────────┘
  │ stride 4       │ │ 4 heads         │        │
  │ → 14 patches   │ │ d_model 128     │        │
  │ d_model 128    │ │ RoPE positions  │        │
  │ 4 layers       │ │                 │        │
  │ channel-indep  │ │ attends pivot   │        │
  │                │ │ to pivot        │        │
  └────────┬───────┘ └──────┬──────────┘        │
           │                │                    │
           │  ┌─────────────▼──────────┐         │
           │  │ AUXILIARY ENCODERS     │         │
           │  │ • RQA scalars (8)      │         │
           │  │ • Volume heatmap CNN   │         │
           │  │   60×32 → 64-d         │         │
           │  │ • S/R density (KDE)    │         │
           │  │ • Candlestick memberships│       │
           │  └─────────────┬──────────┘         │
           │                │                    │
  ┌────────▼────────────────▼────────────────────▼────────┐
  │            CROSS-ATTENTION FUSION                     │
  │  Q = bar tokens, K/V = swing tokens ⊕ auxiliary       │
  │  "which structural pivots explain the current bars?"  │
  │  → 256-d fused representation                         │
  └───────────────────────┬───────────────────────────────┘
                          │
  ┌───────────────────────▼───────────────────────────────┐
  │        SHARED TRUNK   2 × (Dense 256 + GELU + Drop)    │
  └───────────────────────┬───────────────────────────────┘
                          │
   ┌──────────┬───────────┼───────────┬──────────┬────────┐
   ▼          ▼           ▼           ▼          ▼        ▼
┌──────┐ ┌────────┐ ┌─────────┐ ┌────────┐ ┌────────┐ ┌──────┐
│ H1   │ │  H2    │ │   H3    │ │  H4    │ │  H5    │ │  H6  │
│Chart │ │Candle  │ │ Trend + │ │ Swing  │ │Breakout│ │ S/R  │
│patt. │ │patt.   │ │strength │ │struct. │ │ + rev. │ │ conf │
│23-way│ │20 multi│ │4 + reg. │ │ 6-way  │ │2 × Bern│ │2 reg │
└──────┘ └────────┘ └─────────┘ └────────┘ └────────┘ └──────┘
   │          │           │           │          │        │
   └──────────┴───────────┴─────┬─────┴──────────┴────────┘
                                ▼
              ┌─────────────────────────────────┐
              │  H7: DIRECTION + CONFIDENCE     │
              │  3-way softmax + evidential     │
              │  Dirichlet α (uncertainty)      │
              └─────────────────┬───────────────┘
                                ▼
              ┌─────────────────────────────────┐
              │  128-d EMBEDDING → Branches B/E │
              └─────────────────────────────────┘
```

### 7.3 Why PatchTST rather than a plain transformer over bars

Nie et al. (2023) established two ideas that matter here:

- **Patching** — group adjacent time steps into patches before attention. Reduces sequence length quadratically in cost, and gives each token local semantic content rather than a single scalar.
- **Channel independence** — process each input channel with shared weights rather than mixing early. Consistently better on multivariate forecasting, and reduces parameters.

For 60 bars with patch 8 / stride 4, attention runs over 14 tokens instead of 60. On a 3050 that is the difference between comfortable and constrained.

### 7.4 Parameter budget

| Component | Params |
|---|---|
| PatchTST encoder (4 layers, d=128) | ~1.2 M |
| Swing transformer (4 layers, d=128) | ~0.8 M |
| Volume heatmap CNN | ~0.2 M |
| Cross-attention fusion | ~0.4 M |
| Shared trunk | ~0.2 M |
| 7 heads | ~0.3 M |
| Embeddings (with vocab reduced to real cardinality) | ~0.5 M |
| **Total** | **≈ 3.6 M** |

Compare to your current 670 K, of which a large fraction is embedding tables sized 8192 for a vocabulary of one. **Reduce those vocabularies to actual cardinality** — 519 symbols, ~13 sectors, ~23 industries. That alone recovers most of the current overfitting.

---

## 8. Outputs — Mathematical Definitions

| Output | Form | Definition |
|---|---|---|
| Pattern type | Categorical(23) | softmax over chart patterns + NONE |
| Pattern confidence | [0,1] | max softmax, **temperature-calibrated** on validation |
| Trend | Categorical(4) | up / down / range / transition |
| Trend strength | ℝ⁺ | \|β̂\| / se(β̂), OLS on log price — a t-statistic |
| Swing structure | Categorical(6) | HH/HL/LH/LL/EQH/EQL |
| Breakout probability | [0,1] | P(\|r_{t+h}\| > k·ATR ∧ level broken) |
| Reversal probability | [0,1] | P(regime flip within h) from HMM posterior |
| Support confidence | [0,1] | normalised KDE density ρ(p) at nearest level below |
| Resistance confidence | [0,1] | same, above |
| Momentum | ℝ | risk-adjusted: Σr / (σ√n) over window |
| Volatility score | ℝ⁺ | realised vol / long-run vol (Yang–Zhang estimator) |
| Market phase | Simplex(4) | Wyckoff-style: accumulation / markup / distribution / markdown, as HMM posterior |
| Embedding | ℝ¹²⁸ | penultimate trunk activation, L2-normalised |

### 8.1 Confidence must be calibrated, not assumed

Raw softmax is systematically overconfident. Apply **temperature scaling** (Guo et al. 2017): fit a single scalar T on validation minimising NLL of `softmax(z/T)`. One parameter, no retraining, large improvement in reliability.

For a trading system this is not cosmetic. Position size should scale with confidence, and mis-calibrated confidence sizes positions wrongly in exactly the situations that matter.

Better still: **evidential deep learning** (Sensoy et al. 2018) — predict Dirichlet concentration α rather than a point on the simplex, giving a principled separation of *aleatoric* (market is genuinely random here) from *epistemic* (model has not seen this) uncertainty. Epistemic spikes are a natural regime-change detector and a natural "do not trade" signal.

---

## 9. Multi-Task Learning

### 9.1 Why it helps here specifically

Your directional label is extremely noisy — ~64% of windows are NEUTRAL by construction, and the residual is close to the noise floor. Multi-task learning helps in exactly this situation, for three reasons:

1. **Auxiliary tasks act as a regulariser.** Swing structure and candlestick membership are *deterministic* functions of the input — the network can learn them near-perfectly, which forces the shared trunk to encode price geometry properly rather than memorising noise.
2. **Gradient signal density.** A rare directional event provides little gradient. Auxiliary heads fire on every sample.
3. **Representation transfer.** Features useful for "is this a swing high" are useful for "will price reverse".

Caruana (1997) is the canonical reference; the mechanism is inductive-bias transfer through a shared representation.

### 9.2 Loss weighting

Fixed weights are a tuning nightmare across 7 heads. Use **uncertainty weighting** (Kendall, Gal & Cipolla 2018):

```
L = Σ_k  (1 / 2σ_k²) · L_k  +  log σ_k
```

with σ_k learned. Tasks the model cannot fit get large σ and are automatically down-weighted — which is exactly what you want, since some heads (chart patterns) are easy and some (direction) are near-random.

This is strictly better than the DEFA scheme you built. **DEFA is a hand-rolled controller solving a problem with a known closed-form solution, and your own experiment showed it oscillating and slightly reducing macro F1** (0.4925 vs 0.5015). Uncertainty weighting is the principled replacement.

### 9.3 Head-specific losses

| Head | Loss | Reason |
|---|---|---|
| Chart pattern | Focal, γ=2 | Extreme imbalance, most windows are NONE |
| Candlestick | Binary CE per pattern | Multi-label — several can co-occur |
| Trend | Categorical CE + label smoothing 0.1 | Boundaries genuinely fuzzy |
| Swing | Categorical CE | Well-defined |
| Breakout / reversal | Binary CE | Independent Bernoullis |
| S/R confidence | MSE on KDE density | Regression |
| Direction | Focal + evidential | Noisy, imbalanced, needs uncertainty |

---

## 10. Training Strategy

### 10.1 The leakage problem you currently have

**This is the most urgent item in the document.**

Your windows are built with stride 1, so consecutive windows overlap in 59 of 60 bars. Your split is chronological, which is correct — but at the boundary, the last training window's *label* is computed from bars that fall inside validation. With horizon *h*, the final *h* training windows leak.

More seriously: with 59/60 overlap, near-duplicate windows straddle the boundary, so validation is not independent of training even though the timestamps are ordered.

**Fix — purging and embargo** (López de Prado, *Advances in Financial Machine Learning*, ch. 7):

```
purge:    drop training windows whose label horizon extends into validation
embargo:  additionally drop a buffer of ~1% of samples after each boundary
```

Expect measured performance to *drop* after this fix. That drop is the leak being removed, not a regression. Any result not produced under purged splits should be treated as provisional — including the 0.5015 macro F1.

### 10.2 Label generation — weak supervision

You cannot hand-label 185,000 windows. Use **programmatic labelling** (Snorkel; Ratner et al. 2017):

1. Write labelling functions — the geometric rules in §1–§4
2. Each is noisy and may abstain
3. Fit a generative model over their agreements/disagreements to estimate per-function accuracy
4. Produce probabilistic labels
5. Train on those

This is exactly your situation: many imperfect rules, no ground truth, and the disagreement structure between rules is itself informative.

### 10.3 Self-supervised pre-training

With 519 symbols × 6 years you have enormous *unlabelled* data. Pre-train the encoder before touching the noisy directional labels.

- **Masked reconstruction** — mask 40% of patches, reconstruct. Direct analogue of BERT/MAE; PatchTST's own pre-training scheme.
- **Contrastive (TS2Vec, Yue et al. 2022)** — hierarchical contrastive loss over timestamps and instances. Well-suited to financial series.
- **Cross-sectional contrastive** — treat the *same timestamp across correlated symbols* as positive pairs. This teaches the encoder market-wide versus idiosyncratic structure, which is precisely the distinction the tactical branch needs and cannot learn from one stock. I am not aware of this being published for equities; it is the most promising unexplored idea here.

### 10.4 Augmentation — with warnings

| Technique | Safe? | Note |
|---|---|---|
| Time warping | Yes | Preserves structure |
| Magnitude warping | Yes | Simulates volatility regimes |
| Jitter | Careful | Can destroy candlestick semantics |
| Window slicing | Yes | Already implicit in stride |
| **Horizontal flip** | **NO** | Reverses causality — meaningless |
| **Vertical flip** | **Careful** | Equities are asymmetric; up/down have different dynamics |
| Mixup | No | Interpolated candles are not valid OHLC |
| Synthetic patterns | Yes, for pre-training only | Generate textbook H&S, flags with controlled noise; fine-tune on real |

### 10.5 Curriculum

1. Pre-train self-supervised on all symbols, unlabelled
2. Train auxiliary heads only (swings, candlesticks — deterministic, learnable)
3. Add structural heads (chart patterns, S/R)
4. Add directional head last, with the trunk partially frozen
5. Fine-tune end-to-end with low LR

Rationale: learn the geometry before attempting the prediction. Attaching the noisiest head first — which is what you are doing now — lets its noise dominate the shared representation from the start.

### 10.6 Validation

- **Purged, embargoed walk-forward** — never random K-fold
- **Combinatorial purged CV** (López de Prado ch. 12) for path-dependent robustness
- **Deflated Sharpe ratio** — corrects for the number of configurations tried; essential once you start tuning
- **Per-regime breakdown** — a model that works only in trending markets is a regime bet, and you should know that

---

## 11. Research Papers

### Time series foundations
- **PatchTST** — Nie, Nguyen, Sinthong, Kalagnanam (2023), *A Time Series is Worth 64 Words*. Patching + channel independence. **Most directly applicable paper here.**
- **TimesNet** — Wu et al. (ICLR 2023). Reshapes 1-D series into 2-D by discovered periods; a *principled* alternative to GAF's arbitrary 2-D mapping.
- **Are Transformers Effective for Time Series Forecasting?** — Zeng et al. (AAAI 2023). DLinear. The necessary sanity check.
- **Informer** — Zhou et al. (AAAI 2021). ProbSparse attention for long sequences.
- **Autoformer** — Wu et al. (NeurIPS 2021). Decomposition + auto-correlation.
- **N-BEATS** — Oreshkin et al. (ICLR 2020). Interpretable basis expansion.

### Foundation models
- **Chronos** — Ansari et al. (2024), Amazon. Tokenises series and trains a T5-style LM. Relevant if you ever want a pre-trained backbone.
- **TimeGPT** — Garza & Mergenthaler-Canseco (2023). First commercial time-series foundation model.
- **Lag-Llama** — Rasul et al. (2023). Open probabilistic foundation model.

### Financial deep learning
- **DeepLOB** — Zhang, Zohren, Roberts (2019). CNN+LSTM on limit order books. The reference architecture for microstructure — **relevant only if you obtain L2 data.**
- **Universal features of price formation** — Sirignano & Cont (2019). Order-book features generalise across instruments. Strong evidence that microstructure beats chart shape.
- **Deep Momentum Networks** — Lim, Zohren, Roberts (2019). End-to-end training on Sharpe rather than accuracy — directly relevant to your Part 8.
- **Advances in Financial Machine Learning** — López de Prado (2018). Triple-barrier labelling, purged CV, meta-labelling, deflated Sharpe. **Read chapters 3, 7, 12 before your next training run.**

### Imaging time series
- **Wang & Oates (2015)** — *Encoding Time Series as Images*. Origin of GAF and MTF.
- **Eckmann, Kamphorst & Ruelle (1987)** — recurrence plots.
- **Marwan et al. (2007)** — RQA review; where the scalar measures come from.
- **Hatami, Gavet & Debayle (2018)** — CNN on recurrence plots.

### Vision
- **ViT** — Dosovitskiy et al. (2021).
- **Swin Transformer** — Liu et al. (2021). Hierarchical windows; better inductive bias for structured images.
- **ConvNeXt** — Liu et al. (2022). Modernised CNN matching ViT — often the better choice at your data scale.

### Self-supervised
- **TS2Vec** — Yue et al. (AAAI 2022). Hierarchical contrastive for time series.
- **SimCLR** — Chen et al. (2020); **BYOL** — Grill et al. (2020).
- **MAE** — He et al. (2022). Masked autoencoders.

### Uncertainty and multi-task
- **Guo et al. (2017)** — *On Calibration of Modern Neural Networks*. Temperature scaling.
- **Sensoy, Kaplan & Kandemir (2018)** — Evidential deep learning.
- **Kendall, Gal & Cipolla (2018)** — Multi-task uncertainty weighting.
- **Caruana (1997)** — Multitask Learning. The original.

### Weak supervision
- **Ratner et al. (2017)** — Snorkel. Programmatic labelling from noisy rules.

---

## 12. Final Design and Sequenced Plan

### 12.1 What I would build, in priority order

**Stage 0 — Fix what is measurable (1 week, highest value)**

1. Purged/embargoed splits. Re-measure everything. Accept the drop.
2. Reduce embedding vocabularies from 8192 to actual cardinality.
3. Run the GAF-vs-sequence ablation.
4. Replace DEFA with uncertainty weighting.
5. Temperature-calibrate confidence.

Expect: a *lower* but *trustworthy* macro F1, and a much smaller model.

**Stage 0.5 — Containerise and split the machines (2 days)**

Now that a second machine exists, reproducibility stops being hygiene and starts
being throughput. `Dockerfile` + `run_docker.sh` are in the repo.

```
┌──────────────────────────┐        ┌──────────────────────────┐
│   MACHINE A (laptop)     │        │   MACHINE B (second)     │
│   RTX 3050 6GB           │        │   stronger GPU           │
├──────────────────────────┤        ├──────────────────────────┤
│ MySQL (Stock_data)       │        │                          │
│ BUILD  — CPU + I/O bound │ ─────► │ TRAIN — GPU bound        │
│ ~350 windows/s           │ shards │ batch 256+, more epochs  │
│ no GPU used at all       │  only  │ multi-symbol sweeps      │
└──────────────────────────┘        └──────────────────────────┘
         │                                      │
         └────────── same image, same ──────────┘
                    command, same result
```

Why this split: **the build never touches the GPU.** It is pandas, numpy and
gzip. Running it on the machine with the database avoids moving 6 years of OHLCV
over the network, and only the TFRecord shards -- the one artifact training
actually needs -- have to be synced.

Three engineering points that matter more than the container itself:

1. **Artifacts must live on a native Linux filesystem.** `/mnt/d` is NTFS
   through a WSL mount and is the slowest component in the build. Setting
   `ARTIFACTS_DIR=$HOME/branch-a-artifacts` is a one-line change with a larger
   effect than most of the optimisation in this document.

2. **The image pins TF, CUDA and cuDNN together.** The failure it prevents is
   specific and already happened once here: CUDA wheels installed but absent
   from the loader path, TensorFlow registering zero GPUs, and a run proceeding
   on CPU while looking merely slow. The image carries a `HEALTHCHECK` that
   fails immediately if the GPU is not passed through, so that failure cannot
   recur silently.

3. **Source is bind-mounted, not copied.** An edit on the host takes effect on
   the next run with no rebuild, and artifacts are written to the host. A
   container that has to be rebuilt to test a change will stop being used within
   a day.

Sync between machines -- shards only, resumable, and `--partial` files excluded
because a half-written shard must never reach training:

```
rsync -avz --progress --exclude '*.partial' \
      machineA:~/branch-a-artifacts/<experiment>/tfrecords/ \
      ~/branch-a-artifacts/<experiment>/tfrecords/
```

**Stage 1 — Structural feature layer (2 weeks)**

Multi-scale ATR-normalised fractal swings → swing sequence → geometric pattern predicates → KDE support/resistance → RQA scalars → volume heatmap. All deterministic, all causal, all cheap. This is a *feature library*, not a model, and it is independently valuable — you could trade rules off it.

**Stage 2 — Swing transformer (2 weeks)**

The idea from §3.3. Small, cheap, and it is the piece that lets the model see months of structure. Test it alone before fusing.

**Stage 3 — Multi-task heads with weak supervision (3 weeks)**

Snorkel-style label model over the rules from Stage 1; 7 heads; uncertainty weighting; curriculum from §10.5.

**Stage 4 — Self-supervised pre-training (2 weeks)**

Masked patch reconstruction across all 519 symbols, then cross-sectional contrastive. This is where the multi-symbol data finally pays.

**Stage 5 — Evaluation as a trader would (1 week)**

Precision at confidence deciles; expected return per signal net of costs; deflated Sharpe; per-regime breakdown. Only here do you learn whether any of it is tradable.

### 12.2 Recommended replacements

| Current | Replace with | Why |
|---|---|---|
| GAF (6-channel) | Raw sequence + RQA scalars + volume heatmap | 36× cheaper; GAF not invertible and likely redundant |
| CNN over image | PatchTST encoder | Purpose-built for series; patching cuts cost |
| GRU | Keep as a baseline; transformer for long context | GRU is fine at 60 bars, poor at 500 |
| DEFA | Uncertainty weighting (Kendall et al.) | Principled; your own A/B showed DEFA slightly worse |
| Single directional head | 7 multi-task heads | Denser gradient, regularisation, richer output |
| Softmax confidence | Temperature scaling + evidential Dirichlet | Calibrated, and separates the two uncertainties |
| Chronological split | Purged + embargoed walk-forward | Removes real leakage |
| Accuracy / macro F1 | Precision at confidence + deflated Sharpe | Measures the thing you actually care about |
| Hand-built venv per machine | Pinned Docker image, bind-mounted source | Two machines cannot drift; silent CPU fallback becomes impossible |
| Artifacts on `/mnt/d` (NTFS) | Native Linux path via `ARTIFACTS_DIR` | Removes the dominant I/O cost of the build |

### 12.3 The honest expected outcome

Directional prediction from OHLCV alone, net of costs, on liquid NSE equities, is close to the efficient-market boundary. The realistic ceiling for a well-built version of this branch is:

- Macro F1 in the 0.50–0.58 range on 3-class direction
- **Genuine value concentrated in the NEUTRAL/no-trade head** — your 0.967 NEUTRAL precision is already the most tradable result you have, and it is a *risk-management* signal, not an alpha signal
- Structural outputs (swings, S/R, regime) of real value as *features for other branches* rather than as standalone signals

I would set the tactical branch's success criterion accordingly: **not "predicts direction" but "produces a calibrated 128-d market-state embedding and a reliable no-trade filter."** That is achievable, defensible, and genuinely useful to branches B and E. Framing it as a direction predictor sets it up to fail against a bar it was never going to clear.

The single highest-leverage change available to you is not architectural at all — it is obtaining **order book or tick data**. Sirignano & Cont's result stands in stark contrast to the chart-pattern literature: microstructure features generalise across instruments and carry measurable predictive content. Chart shapes largely do not. If Sharekhan's feed exposes best bid/ask, capturing it would do more for this branch than every item above combined.
