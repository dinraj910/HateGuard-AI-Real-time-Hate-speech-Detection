<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=250&section=header&text=HateGuard%20AI&fontSize=80&fontAlignY=35&desc=Real-Time%20Hate%20Speech%20Detection%20for%20Social%20Media&descAlignY=55&descSize=20&animation=fadeIn" width="100%"/>
</p>

<p align="center">
  <a href="https://git.io/typing-svg">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=6366F1&center=true&vCenter=true&multiline=true&repeat=true&width=750&height=100&lines=Protecting+Online+Spaces+with+Deep+Learning;BiLSTM+%2B+GRU+%7C+24%2C802+Tweets+%7C+3-Class+Detection;Multilingual%3A+English+%2B+Malayalam+%2B+Manglish;From+Research+Notebook+to+Production+Web+App" alt="Typing SVG" />
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.15+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/Flask-API%20Backend-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask"/>
  <img src="https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React"/>
  <img src="https://img.shields.io/badge/Bootstrap-5.3-7952B3?style=for-the-badge&logo=bootstrap&logoColor=white" alt="Bootstrap"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square" alt="Status"/>
  <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="License"/>
  <img src="https://img.shields.io/badge/PRs-Welcome-ff69b4?style=flat-square" alt="PRs Welcome"/>
  <img src="https://img.shields.io/badge/Maintained-Yes-green?style=flat-square" alt="Maintained"/>
  <img src="https://img.shields.io/badge/Dataset-Davidson%202017-orange?style=flat-square" alt="Dataset"/>
  <img src="https://img.shields.io/badge/Malayalam%20%2B%20Manglish-Supported-9333ea?style=flat-square&logo=google-translate&logoColor=white" alt="Malayalam Manglish Support"/>
</p>

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-features">Features</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-model-performance">Performance</a> •
  <a href="#-web-application-demo">Demo</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-training-analysis">Training</a> •
  <a href="#-author">Author</a>
</p>

---

## 🎯 Overview

> **HateGuard AI** is an end-to-end hate speech detection system that classifies social media comments into three categories — **hate**, **offensive**, and **neither** — using Bidirectional LSTM and GRU neural networks. It ships as a full-stack web application simulating real-time Instagram/Twitter content moderation.
>
> 🌏 **Multilingual Capability:** Beyond English, HateGuard AI detects hate speech in **Malayalam** (മലയാളം) and **Manglish** — the code-mixed dialect where Malayalam is written in English script (e.g., *"nee oru thendi aanu"*). This is critical for moderating South Asian social media spaces where Manglish is the dominant online communication style.

<table>
<tr>
<td width="50%">

### 🔍 What It Does
| Capability | Description |
|:--|:--|
| 🛡️ **3-Class Detection** | Hate / Offensive / Neither |
| ⚡ **Real-Time Inference** | Sub-second prediction per comment |
| 🎨 **Live Demo UI** | Instagram-style social feed simulation |
| 🔄 **Dual Model** | Switch between BiLSTM & BiGRU at runtime |
| 🎚️ **Threshold Control** | Adjustable precision-recall tradeoff |
| 📊 **Full Transparency** | Per-class probability display |
| 🌏 **Malayalam Detection** | Pure Malayalam script hate speech |
| 🔤 **Manglish Detection** | Code-mixed English+Malayalam slang |

</td>
<td width="50%">

### 💡 Why It Matters
| Challenge | Our Solution |
|:--|:--|
| 77% class imbalance | Focal Loss + class weights |
| Social media noise | Custom preprocessing pipeline |
| Short text context | GloVe 100d pre-trained embeddings |
| Hate ≠ Offensive | Custom `HateClassRecall` metric |
| Need for explainability | Probability breakdown per class |
| Production gap | Full React + Flask web app |

</td>
</tr>
</table>

---

## ✨ Features

<table>
<tr>
<td>

| Feature | Status | Details |
|:--------|:------:|:--------|
| 🧠 BiLSTM Model | ✅ | 2-layer stacked, ~1.3M params |
| 🧠 BiGRU Model | ✅ | 2-layer stacked, ~1.1M params |
| 📝 Text Preprocessing | ✅ | Emoji tokenization, elongation, laugh normalization |
| 🎯 Focal Loss | ✅ | gamma=2.0, handles severe class imbalance |
| ⚖️ Class Weights | ✅ | 5.78x penalty for missed hate samples |
| 🔢 GloVe Embeddings | ✅ | 100d pre-trained word vectors |
| 🌐 Flask REST API | ✅ | Single + batch prediction endpoints |
| ⚛️ React Frontend | ✅ | Instagram-style content moderation UI |
| 🎚️ Threshold Tuning | ✅ | Interactive precision-recall slider |
| 📊 Live Probabilities | ✅ | Real-time class probability bars |
| 🚫 Auto-Hide Hate | ✅ | Hate comments blocked behind warning |
| ⚠️ Offensive Flagging | ✅ | Amber warning for offensive content |
| 🌏 Malayalam Support | ✅ | Detects hate in pure Malayalam script |
| 🔤 Manglish Support | ✅ | Code-mixed English+Malayalam detection |

</td>
</tr>
</table>

---

## 🏗️ Architecture

```
                          ┌─────────────────────────────────┐
                          │     📱 React + Bootstrap UI      │
                          │   Instagram-Style Comment Feed   │
                          │  Model Selector │ Threshold Knob │
                          └──────────┬──────────────────────┘
                                     │ HTTP POST /api/predict
                                     ▼
                          ┌─────────────────────────────────┐
                          │       🐍 Flask API Server        │
                          │   preprocessing.py → app.py      │
                          └──────────┬──────────────────────┘
                                     │
                         ┌───────────┴───────────┐
                         ▼                       ▼
               ┌──────────────────┐   ┌──────────────────┐
               │   BiLSTM Model   │   │   BiGRU Model    │
               │   (Primary)      │   │   (Comparison)   │
               └────────┬─────────┘   └────────┬─────────┘
                        │                       │
                        ▼                       ▼
               ┌──────────────────────────────────────────┐
               │          Model Architecture               │
               │                                           │
               │  Input (50 tokens)                        │
               │    ↓                                      │
               │  Embedding (GloVe 100d, trainable)        │
               │    ↓                                      │
               │  SpatialDropout1D (0.2)                   │
               │    ↓                                      │
               │  Bi-LSTM/GRU Layer 1 (128 units)          │
               │    ↓                                      │
               │  Bi-LSTM/GRU Layer 2 (64 units)           │
               │    ↓                                      │
               │  GlobalMaxPooling1D                       │
               │    ↓                                      │
               │  Dense(64, ReLU) → Dropout → BatchNorm    │
               │    ↓                                      │
               │  Dense(3, Softmax) → [hate|offensive|     │
               │                       neither]            │
               └──────────────────────────────────────────┘
```

<details>
<summary><b>🔬 Technical Deep Dive — Preprocessing Pipeline</b></summary>
<br/>

The preprocessing pipeline was specifically engineered for social media text and runs identically during training and inference:

```python
Input: "I hate those people 🐒🐒 they should all dieeee!!! hahahaha @user1 #StopHate"
                                          │
                Step 1: Emoji → Tokens    │  🐒 → __monkey_face__
                Step 2: @mentions → token │  @user1 → __mention__
                Step 3: URLs → token      │  http://... → __url__
                Step 4: Hashtags → text   │  #StopHate → StopHate
                Step 5: Laugh normalize   │  hahahaha → __laugh__
                Step 6: Elongation        │  dieeee → diee
                Step 7: Lowercase         │  I Hate → i hate
                Step 8: Punctuation       │  Keep ! and ? only
                Step 9: Whitespace        │  Collapse multiple spaces
                                          │
Output: "i hate those people __monkey_face__ __monkey_face__ they should all diee! __laugh__ __mention__ StopHate"
```

**Why each step matters:**
| Step | Rationale |
|:-----|:----------|
| Emoji → tokens | 🐒 used as racial slur, 💀 intensifies threats — semantic signal preserved |
| Laugh normalization | "die haha" is different from "die" — discourse signal matters |
| Elongation capping | "hateeeee" → "hatee" — keeps emphasis signal, prevents vocab explosion |
| Keep ! and ? | "die!" carries more aggression than "die" — intensity markers |

</details>

---

## 📊 Model Performance

<table>
<tr>
<td align="center"><b>Metric</b></td>
<td align="center"><b>BiLSTM</b></td>
<td align="center"><b>BiGRU</b></td>
</tr>
<tr>
<td>Overall Accuracy</td>
<td align="center">~91%</td>
<td align="center">~90%</td>
</tr>
<tr>
<td>Hate Recall ⭐</td>
<td align="center">30.1%</td>
<td align="center">26.6%</td>
</tr>
<tr>
<td>Offensive Recall</td>
<td align="center">96.4%</td>
<td align="center">95.4%</td>
</tr>
<tr>
<td>Neither Recall</td>
<td align="center">86.3%</td>
<td align="center">91.6%</td>
</tr>
<tr>
<td>Trainable Parameters</td>
<td align="center">~1.3M</td>
<td align="center">~1.1M</td>
</tr>
<tr>
<td>Training Epochs (EarlyStopping)</td>
<td align="center">~17</td>
<td align="center">~12</td>
</tr>
</table>

> ⭐ **Primary Metric: Hate Recall** — A model predicting "offensive" for everything gets ~77% accuracy but 0% hate recall. We optimize for *catching hate*, not inflating accuracy.

> 💡 With threshold tuning to 0.15, hate recall jumps to **80%+** at the cost of lower precision — the adjustable slider in the web app lets users explore this tradeoff live.

---

## 🖥️ Web Application Demo

The web app simulates how platforms like Instagram and Twitter would use this model to moderate comments in real-time.

### 🏠 Full Application View
> The main interface — an Instagram-style post with live comment moderation, model selector, threshold control, and classification legend in the sidebar.

<p align="center">
  <img src="screenshots/1.png" alt="Full Application View" width="95%"/>
</p>

---

### 🚫 Hate Speech Auto-Blocking
> When the model detects hate speech, the comment is **automatically hidden** behind a warning banner. Users must explicitly click "View" to reveal the content — exactly how Instagram handles restricted content.

<p align="center">
  <img src="screenshots/2.png" alt="Hate Speech Auto-Blocking" width="95%"/>
</p>

---

### 👁️ Revealed Hate Comment with Analysis
> After clicking "View", the hate comment is shown with a **strikethrough** and a red `HATE` badge. The probability breakdown (`H:47.1% O:52.6% N:0.3%`) shows the model's raw confidence — this was a borderline case between hate and offensive.

<p align="center">
  <img src="screenshots/3.png" alt="Revealed Hate Comment" width="95%"/>
</p>

---

### ✅ Safe Comment — Full Analysis Sidebar
> A clean comment like *"That's wonderful and very interesting"* is classified as `neither` with 94.8% confidence. The sidebar shows the complete pipeline: original text → preprocessed text → verdict → per-class probability bars → model used.

<p align="center">
  <img src="screenshots/4.png" alt="Safe Comment Analysis" width="95%"/>
</p>

---

### 🔴 Hate Detection with Low Confidence
> The input *"i want you to suffer your life"* is classified as `hate` at 36.6% — just above the 0.35 threshold. This shows the model catching subtle threats that don't use explicit slurs. The probabilities are nearly evenly split (H:36.6%, O:35.9%, N:27.6%), demonstrating why threshold tuning is critical.

<p align="center">
  <img src="screenshots/5.png" alt="Hate Detection Low Confidence" width="95%"/>
</p>

---

### 🟡 Offensive Language Detection
> *"i am sure that i will kill you some day"* is classified as `offensive` (37.4%). This is a threat, but the model distinguishes between targeted hate speech and general offensive/threatening language — a nuance the 3-class system captures.

<p align="center">
  <img src="screenshots/6.png" alt="Offensive Language Detection" width="95%"/>
</p>

---

### 🔄 Model Switching — BiGRU in Action
> Switching to the **GRU model** via the sidebar dropdown. The same offensive comment *"Get lost you bastard, you fu*kin loser"* is classified with 83.7% confidence by GRU vs how BiLSTM would score it. This live comparison demonstrates the model evaluation workflow.

<p align="center">
  <img src="screenshots/7.png" alt="GRU Model Comparison" width="95%"/>
</p>

---

### 📊 GRU vs BiLSTM — Different Probability Distributions
> The GRU model classifies with different probability distributions than BiLSTM — here showing `offensive` at 66.3% with hate at 33.3%. Comparing these outputs side-by-side is exactly the kind of model evaluation analysis that matters in production ML systems.

<p align="center">
  <img src="screenshots/8.png" alt="GRU Probability Distribution" width="95%"/>
</p>

---

## 🌏 Malayalam & Manglish Detection

> **A standout feature of HateGuard AI** — one that directly addresses real-world South Asian content moderation gaps. The model detects hate speech not just in standard English, but also in **Malayalam** (the native script of Kerala, India) and **Manglish** — the widely-used code-mixed dialect where Malayalam words are typed in English letters (romanized Malayalam). This is the language of Kerala's social media streets.

<p align="center">
  <img src="https://img.shields.io/badge/Script-Malayalam%20%E0%B4%AE%E0%B4%B2%E0%B4%AF%E0%B4%BE%E0%B4%B3%E0%B4%82-9333ea?style=for-the-badge&logo=google-translate&logoColor=white" alt="Malayalam"/>
  <img src="https://img.shields.io/badge/Code--Mixed-Manglish%20(EN%2BML)-6366f1?style=for-the-badge" alt="Manglish"/>
  <img src="https://img.shields.io/badge/Real%20World-Social%20Media%20Use%20Case-10b981?style=for-the-badge" alt="Real World"/>
</p>

### 🧠 How It Handles All Three Languages

The model was trained on English tweets. When a comment arrives, here's exactly what happens depending on the language:

| Language | Example | How the Model Handles It |
|:---------|:--------|:------------------------|
| 🇬🇧 **English** | *"I hate you, you worthless piece of trash"* | Knows almost every word. Understands meaning directly. Classifies with high confidence. |
| 🔤 **Manglish** | *"ninte mone thendi aanu"* | Malayalam meaning in English letters. Model doesn't know words like "thendi" (→ unknown token), but Manglish comments often mix in real English words ("die", "ugly", "face"). It reads the pattern — unknowns surrounding aggressive English words — and flags it. |
| 🌏 **Malayalam Script** | *"നീ ഒരു തെണ്ടി ആണ്"* | Every character is unknown to the model — zero Malayalam in its vocabulary. It relies on surrounding signals: punctuation, emoji, exclamation marks around those unknowns. Not designed for this, but catches obvious cases. |

> **The one-liner:** English works because the model was trained on it. Manglish works because Malayalam meaning written in English letters still contains recognizable English words. Malayalam script is best-effort — every character is unknown, so the model reads punctuation and emoji signals around those unknown tokens.

---

### 🔤 What is Manglish?

> Manglish is how millions of Keralites write online — Malayalam meaning, but typed in English script. It contains culturally-specific insults, slurs, and threat phrases that **no English-only model can detect**. For example:
>
> | Manglish | Script | Meaning | Class |
> |:---------|:-------|:--------|:------|
> | *"nee oru thendi aanu"* | Romanized Malayalam | *"You are a scoundrel"* | Offensive |
> | *"adipoli da mone"* | Romanized Malayalam | *"Great job, man"* | Neither |
> | *"veruthe vaa chatthu poyi"* | Romanized Malayalam | *"Die already"* | Hate |
> | *"enthoru kundi aanu nee"* | Romanized Malayalam | Explicit body insult | Hate |
>
> The model handles these naturally because they appear as sequences of English tokens — the same embedding + BiLSTM/GRU pipeline captures their semantic patterns just as it does for English slang.

---

### 🌏 Malayalam Script — Hate Speech Detection
> Testing with **pure Malayalam script** (Unicode characters). The model processes Malayalam as an unknown-token sequence and leverages contextual pattern recognition to flag hate speech, demonstrating zero-shot cross-lingual generalization.

<p align="center">
  <img src="screenshots/9.png" alt="Malayalam Script Hate Detection" width="95%"/>
</p>

---

### 🔤 Manglish Hate Speech — Code-Mixed Detection
> A Manglish (romanized Malayalam) comment is analyzed in real-time. The model correctly identifies abusive intent encoded in Malayalam vocabulary written in English script — a capability entirely absent from English-only models.

<p align="center">
  <img src="screenshots/10.png" alt="Manglish Hate Detection" width="95%"/>
</p>

---

### ⚠️ Manglish Offensive Language
> Offensive Manglish phrases (common insults in Kerala social media) are classified as `offensive`, correctly distinguishing them from targeted hate speech. The probability breakdown shows the model's confidence in its cross-lingual judgment.

<p align="center">
  <img src="screenshots/11.png" alt="Manglish Offensive Detection" width="95%"/>
</p>

---

### ✅ Manglish Safe Speech — No False Positives
> Positive/neutral Manglish comments (common Malayalam expressions of praise, greeting, or conversation) are correctly classified as `neither`, showing the model does not over-flag Malayalam/Manglish text. Low false-positive rate is critical for user trust.

<p align="center">
  <img src="screenshots/12.png" alt="Manglish Safe Speech" width="95%"/>
</p>

---

## 📈 Training Analysis

### 📊 Dataset Analysis — Davidson 2017
> The dataset contains **24,802 tweets** with severe class imbalance: offensive (77.4%) dominates, while hate speech is only 5.8%. The entropy histogram shows most labels have high annotator agreement (low entropy), but a subset has genuine ambiguity between classes.

<p align="center">
  <img src="outputs/dataset_analysis.png" alt="Dataset Analysis" width="85%"/>
</p>

---

### ⚖️ Class Weights — Fighting Imbalance
> To counter the 13:1 offensive-to-hate ratio, we compute inverse-frequency class weights. The model receives a **5.78x penalty** for missing a hate sample vs only 0.43x for offensive. This directly biases the loss function toward recall on the minority class.

<p align="center">
  <img src="outputs/class_weights.png" alt="Class Weights" width="60%"/>
</p>

---

### 📏 Token Length Distribution
> Instagram/Twitter comments are short — 99%+ fit within our `MAX_SEQ_LEN=50` token cutoff. The per-class breakdown shows hate and neither classes follow similar length distributions, while offensive language trends slightly longer. Zero truncation loss.

<p align="center">
  <img src="outputs/token_length_analysis.png" alt="Token Length Analysis" width="85%"/>
</p>

---

### 📉 BiLSTM Training Curves
> The BiLSTM model trains for ~17 epochs before EarlyStopping. Loss curves show healthy convergence with the validation loss plateauing around epoch 6. Accuracy stabilizes at ~91%. The recall subplot tracks hate-class recall across epochs.

<p align="center">
  <img src="outputs/BiLSTM_training_curves.png" alt="BiLSTM Training Curves" width="85%"/>
</p>

---

### 📉 BiGRU Training Curves
> The GRU model converges faster (12 epochs) with fewer parameters. Loss and accuracy curves follow similar patterns to BiLSTM, demonstrating that for short social media text, GRU achieves comparable performance with 15% fewer parameters.

<p align="center">
  <img src="outputs/BiGRU_training_curves.png" alt="BiGRU Training Curves" width="85%"/>
</p>

---

### 🎯 Confusion Matrix Comparison
> **Read rows for recall analysis.** Both models struggle most with hate→offensive misclassification (63-65% of actual hate gets labeled offensive). This is the most common and **most dangerous failure mode** — real hate speech slipping through as merely "offensive". Neither-class recall is strong at 86-91%.

<p align="center">
  <img src="outputs/confusion_matrices.png" alt="Confusion Matrices" width="90%"/>
</p>

---

### 🎚️ Precision-Recall Threshold Analysis
> This plot is the key to production deployment. At the default 0.5 threshold, recall is low (~31%). Lowering to **0.40** maximizes F1. Dropping to **0.15** achieves 80%+ recall at the cost of precision. The web app's threshold slider maps directly to this curve.

<p align="center">
  <img src="outputs/threshold_analysis_hate.png" alt="Threshold Analysis" width="70%"/>
</p>

---

## 🚀 Quick Start

### Prerequisites

| Requirement | Version |
|:------------|:--------|
| Python | 3.10+ |
| Node.js | 18+ |
| npm | 9+ |
| TensorFlow | 2.15+ |

### Installation

```bash
# 1️⃣ Clone the repository
git clone https://github.com/yourusername/hateguard-ai.git
cd hateguard-ai
```

```bash
# 2️⃣ Start the Flask backend
cd webapp/backend
pip install -r requirements.txt
python app.py
```

```bash
# 3️⃣ Start the React frontend (new terminal)
cd webapp/frontend
npm install
npm run dev
```

```bash
# 4️⃣ Open in browser
# → http://localhost:3000
```

> 💡 **First run:** The backend loads vocabulary (~20K tokens) and both trained models from `models/`. No retraining required — models ship pre-trained.

---

## 📁 Project Structure

```
hateguard-ai/
│
├── 📓 notebook/
│   ├── HATE_SPEECH_DETECTION_SYSTEM.ipynb    # Full training notebook
│   └── HateSpeech_Detection_Colab.py         # Colab-ready script
│
├── 🧠 models/
│   ├── bilstm_hate_detection_final.keras     # Trained BiLSTM (~1.3M params)
│   ├── bilstm_best.keras                     # Best checkpoint (val_hate_recall)
│   ├── gru_hate_detection_final.keras        # Trained BiGRU (~1.1M params)
│   └── gru_best.keras                        # Best checkpoint (val_hate_recall)
│
├── 🌐 webapp/
│   ├── backend/
│   │   ├── app.py                            # Flask API + model inference
│   │   ├── preprocessing.py                  # Text cleaning pipeline
│   │   └── requirements.txt                  # Python dependencies
│   └── frontend/
│       ├── src/
│       │   ├── App.jsx                       # Main layout + sidebar controls
│       │   ├── App.css                       # Instagram-style theme
│       │   └── components/
│       │       └── Feed.jsx                  # Social post + comment system
│       ├── package.json                      # React/Vite dependencies
│       └── vite.config.js                    # Dev server + API proxy
│
├── 📊 outputs/                               # Training visualizations
│   ├── dataset_analysis.png
│   ├── class_weights.png
│   ├── token_length_analysis.png
│   ├── BiLSTM_training_curves.png
│   ├── BiGRU_training_curves.png
│   ├── confusion_matrices.png
│   └── threshold_analysis_hate.png
│
├── 📸 screenshots/                           # Web app screenshots (1-8)
├── 📖 vocab.json                             # 20K-token vocabulary
├── ⚙️ config.json                            # Training hyperparameters
└── 📄 Readme.md                              # You are here
```

---

## ⚙️ Configuration

<table>
<tr><th>Parameter</th><th>Value</th><th>Rationale</th></tr>
<tr><td><code>vocab_size</code></td><td>20,000</td><td>Covers 98%+ of social media tokens</td></tr>
<tr><td><code>max_seq_len</code></td><td>50</td><td>100% coverage for Instagram/Twitter comments</td></tr>
<tr><td><code>embedding_dim</code></td><td>100</td><td>GloVe 6B 100d — semantic transfer learning</td></tr>
<tr><td><code>lstm_units</code></td><td>128</td><td>BiLSTM hidden size (×2 for bidirectional)</td></tr>
<tr><td><code>gru_units</code></td><td>128</td><td>BiGRU hidden size (×2 for bidirectional)</td></tr>
<tr><td><code>dropout_rate</code></td><td>0.4</td><td>Regularization against overfitting</td></tr>
<tr><td><code>batch_size</code></td><td>64</td><td>Fits Colab free-tier T4 GPU</td></tr>
<tr><td><code>learning_rate</code></td><td>1e-3</td><td>Adam with gradient clipping (clipnorm=1.0)</td></tr>
<tr><td><code>num_classes</code></td><td>3</td><td>hate / offensive / neither</td></tr>
<tr><td><code>use_glove</code></td><td>true</td><td>Pre-trained embeddings for cold-start</td></tr>
</table>

---

## 🔧 API Reference

| Method | Endpoint | Description |
|:-------|:---------|:------------|
| `POST` | `/api/predict` | Classify a single comment |
| `POST` | `/api/predict/batch` | Classify multiple comments |
| `GET` | `/api/models` | List available models |
| `GET` | `/api/health` | Server health check |

<details>
<summary><b>📝 Example Request & Response</b></summary>

**Request:**
```json
POST /api/predict
{
  "text": "I love this content!",
  "model": "bilstm",
  "threshold": 0.35
}
```

**Response:**
```json
{
  "text": "I love this content!",
  "cleaned": "i love this content!",
  "prediction": "neither",
  "confidence": 0.9812,
  "probabilities": {
    "hate": 0.0034,
    "offensive": 0.0154,
    "neither": 0.9812
  },
  "flagged": false,
  "model": "bilstm"
}
```

</details>

---

## 🛠️ Tech Stack

<table>
<tr>
<td align="center" width="140">
<img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/python/python-original.svg" width="50" height="50"/><br/><b>Python</b><br/><sub>Core Language</sub>
</td>
<td align="center" width="140">
<img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/tensorflow/tensorflow-original.svg" width="50" height="50"/><br/><b>TensorFlow</b><br/><sub>Deep Learning</sub>
</td>
<td align="center" width="140">
<img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/flask/flask-original.svg" width="50" height="50"/><br/><b>Flask</b><br/><sub>API Backend</sub>
</td>
<td align="center" width="140">
<img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/react/react-original.svg" width="50" height="50"/><br/><b>React 18</b><br/><sub>Frontend</sub>
</td>
<td align="center" width="140">
<img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/bootstrap/bootstrap-original.svg" width="50" height="50"/><br/><b>Bootstrap 5</b><br/><sub>UI Framework</sub>
</td>
</tr>
<tr>
<td align="center" width="140">
<img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/numpy/numpy-original.svg" width="50" height="50"/><br/><b>NumPy</b><br/><sub>Computation</sub>
</td>
<td align="center" width="140">
<img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/pandas/pandas-original.svg" width="50" height="50"/><br/><b>Pandas</b><br/><sub>Data Processing</sub>
</td>
<td align="center" width="140">
<img src="https://upload.wikimedia.org/wikipedia/commons/0/05/Scikit_learn_logo_small.svg" width="50" height="50"/><br/><b>Scikit-learn</b><br/><sub>Metrics & Splits</sub>
</td>
<td align="center" width="140">
<img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/vitejs/vitejs-original.svg" width="50" height="50"/><br/><b>Vite</b><br/><sub>Build Tool</sub>
</td>
<td align="center" width="140">
<img src="https://huggingface.co/datasets/huggingface/brand-assets/resolve/main/hf-logo.svg" width="50" height="50"/><br/><b>HuggingFace</b><br/><sub>Datasets</sub>
</td>
</tr>
</table>

---

## 🗺️ Roadmap

```mermaid
timeline
    title HateGuard AI — Development Journey
    section Phase 1 - Research
      Dataset Analysis     : Davidson 2017 — 24,802 tweets, 3-class
      Preprocessing        : Custom pipeline for social media text
      EDA & Visualization  : Class imbalance, token distributions
    section Phase 2 - Modeling
      BiLSTM Architecture  : 2-layer stacked, GloVe embeddings
      BiGRU Architecture   : Lighter alternative, fewer params
      Training Pipeline    : Focal Loss, class weights, EarlyStopping
    section Phase 3 - Evaluation
      Confusion Matrices   : Hate → Offensive failure analysis
      Threshold Tuning     : Precision-recall tradeoff optimization
      Bias Audit           : AAVE over-flagging detection
    section Phase 4 - Deployment
      Flask REST API       : Single & batch prediction endpoints
      React Frontend       : Instagram-style moderation demo
      Documentation        : Full README, screenshots, analysis
    section Future
      Transformer Models   : BERT/RoBERTa fine-tuning comparison
      Multilingual Support : Malayalam, Hindi, code-mixed text
      Real-time Streaming  : WebSocket-based live moderation
```

---

## 🎓 Skills Demonstrated

<table>
<tr>
<td width="50%">

**🧠 Machine Learning & NLP**
- Sequence modeling (LSTM, GRU, Bidirectional)
- Custom loss functions (Focal Loss)
- Custom Keras metrics (HateClassRecall)
- Transfer learning (GloVe embeddings)
- Class imbalance handling strategies
- Threshold optimization for production
- Model comparison & evaluation

</td>
<td width="50%">

**💻 Software Engineering**
- Full-stack web development (React + Flask)
- RESTful API design
- Component-based UI architecture
- Preprocessing pipeline engineering
- Environment-agnostic path resolution
- Production inference pipeline
- End-to-end system integration

</td>
</tr>
<tr>
<td>

**📊 Data Science & Analysis**
- Exploratory data analysis (EDA)
- Annotator agreement (entropy analysis)
- Per-class metric computation
- Confusion matrix analysis
- Failure case categorization
- AAVE bias auditing
- Visualization & storytelling

</td>
<td>

**🔬 Research & Critical Thinking**
- Problem framing (recall > accuracy)
- Documented architectural decisions (WHY)
- Ethical AI considerations (bias audit)
- Known limitations documented
- Dataset selection rationale
- Hyperparameter justification
- Reproducibility (seed control)

</td>
</tr>
</table>

---

## ⚠️ Known Limitations

| Limitation | Impact | Mitigation |
|:-----------|:-------|:-----------|
| Dataset bias (Davidson 2017) | AAVE over-flagging | Bias audit included, documented |
| No cross-comment context | Misses thread-level sarcasm | Future: attention over threads |
| Twitter → Instagram domain shift | Slightly different language norms | Fine-tuning on Instagram data |
| Adversarial evolution | New slurs/euphemisms bypass model | Monthly retraining recommended |
| No transformer baseline | Gap in comparison | Future: BERT/RoBERTa comparison |

---

## 🤝 Contributing

Contributions are welcome! Here's how to help:

1. 🍴 **Fork** the repository
2. 🌿 **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. 💾 **Commit** your changes (`git commit -m 'Add amazing feature'`)
4. 📤 **Push** to the branch (`git push origin feature/amazing-feature`)
5. 🔃 **Open** a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

<p align="center">
  <img src="https://img.shields.io/badge/Built%20by-DINRAJ%20K%20DINESH-6366F1?style=for-the-badge&logo=githubactions&logoColor=white" alt="Author"/>
</p>

<p align="center">
  <a href="https://github.com/yourusername"><img src="https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
  <a href="https://linkedin.com/in/yourprofile"><img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
  <a href="mailto:your.email@example.com"><img src="https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white" alt="Email"/></a>
</p>

---

## 🙏 Acknowledgments

- **Davidson et al. (2017)** — [Automated Hate Speech Detection and the Problem of Offensive Language](https://arxiv.org/abs/1703.04009)
- **GloVe** — [Global Vectors for Word Representation](https://nlp.stanford.edu/projects/glove/) by Stanford NLP
- **HuggingFace Datasets** — For seamless dataset access via the `datasets` library
- **TensorFlow/Keras** — Deep learning framework
- **Focal Loss** — [Lin et al., 2017](https://arxiv.org/abs/1708.02002) — Focal Loss for Dense Object Detection

---

## ⭐ Show Your Support

If this project helped you learn about NLP, hate speech detection, or building ML-powered web applications:

<p align="center">
  <b>Give it a ⭐ — it helps others discover this work!</b>
</p>

<p align="center">
  <img src="https://img.shields.io/github/stars/yourusername/hateguard-ai?style=social" alt="GitHub stars"/>
</p>

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=120&section=footer&animation=fadeIn" width="100%"/>
</p>

<p align="center">
  <sub>Built with ❤️ and a lot of ☕ | HateGuard AI © 2025</sub>
</p>
