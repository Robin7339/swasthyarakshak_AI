# 🧠 SwasthyaRakshak AI — Model Architecture Documentation

> **One-Line Summary:** SwasthyaRakshak uses a HuggingFace Sentence-BERT for NLP, fused with 3 parallel AI branches — XGBoost for clinical data, LSTM for smartwatch time-series, and GNN for population clustering — combined through weighted multimodal fusion into a 6-disease risk prediction with SHAP explainability.

---

## Overall System Architecture

```mermaid
graph TD
    subgraph "Data Sources"
        DS1["📝 Manual Health Input<br/>(Rural Pipeline)"]
        DS2["⌚ Smartwatch / Google Fit<br/>(Urban Pipeline)"]
        DS3["🗺️ Community Health Data<br/>(GNN Pipeline)"]
        DS4["💬 User Chat Messages<br/>(NLP Pipeline)"]
    end

    subgraph "AI Engine (Layer 3)"
        A["Branch A: XGBoost<br/>Tabular Clinical Scoring"]
        B["Branch B: LSTM<br/>Time-Series Analysis"]
        C["Branch C: GNN<br/>Population Risk"]
        F["Multimodal Fusion<br/>(Weighted Average)"]
        A --> F
        B --> F
        C --> F
    end

    subgraph "Explainability (Layer 5)"
        SHAP["SHAP Feature<br/>Importance"]
    end

    subgraph "NLP Chatbot (Layer 9)"
        NLP["Sentence-BERT<br/>all-MiniLM-L6-v2"]
    end

    subgraph "Outbreak (Layer 15)"
        MC["Monte Carlo<br/>Simulation"]
    end

    DS1 --> A
    DS2 --> B
    DS3 --> C
    DS4 --> NLP
    F --> SHAP
    DS3 --> MC
    F --> OUT["6-Disease Risk Score<br/>+ Confidence + Level"]
```

---

## Model 1: Sentence-BERT — NLP Health Chatbot

| Property | Value |
|----------|-------|
| **HuggingFace Model** | `sentence-transformers/all-MiniLM-L6-v2` |
| **Type** | Transformer Encoder (distilled BERT) |
| **Parameters** | 22.7 million |
| **Embedding Dim** | 384 |
| **Size** | ~80 MB |
| **Runs on** | CPU (no GPU needed) |
| **File** | `backend/ai/chatbot.py` |

### Architecture

```mermaid
graph LR
    A["User Message<br/>'எனது நீரிழிவு ஆபாயம்?'"] --> B["WordPiece<br/>Tokenizer"]
    B --> C["6-Layer Transformer<br/>Encoder"]
    C --> D["Mean Pooling<br/>(384-dim vector)"]
    D --> E["Cosine Similarity<br/>vs Intent Embeddings"]
    E --> F{"Best Match<br/>> 0.35?"}
    F -->|Yes| G["Matched Intent<br/>e.g. diabetes (0.80)"]
    F -->|No| H["Fallback: general"]
    G --> I["Fetch User DB Data<br/>→ Generate Response"]
```

### How It Works
1. **Startup:** All intent example phrases (120+) are pre-encoded into 384-dim embeddings
2. **Runtime:** User message → tokenized → 6 transformer layers → mean pooling → 384-dim vector
3. **Matching:** Cosine similarity between user embedding and all intent embeddings
4. **Threshold:** If best similarity > 0.35, intent is classified; otherwise → general response
5. **Response:** Intent + user's real DB data → multilingual response (Tamil/Hindi/English)

### Supported Intents
`greeting`, `risk_query`, `diabetes`, `hypertension`, `cardiovascular`, `stroke`, `diet`, `exercise`, `sleep`, `stress`, `vitals`, `trends`, `emergency`

---

## Model 2: XGBoost Tabular Scoring (Branch A)

| Property | Value |
|----------|-------|
| **Type** | Gradient Boosted Trees (algorithmic prototype) |
| **Input** | 12 clinical features |
| **Output** | 6 disease risk scores (0-100) |
| **Activation** | Sigmoid (non-linear) |
| **File** | `backend/ai/risk_engine.py` → `_tabular_risk_scoring()` |

### Architecture

```mermaid
graph TD
    subgraph "12 Input Features"
        F1["BP Systolic / Diastolic"]
        F2["Fasting Glucose"]
        F3["BMI + Waist Circumference"]
        F4["Cholesterol"]
        F5["Smoking / Alcohol"]
        F6["Age / Gender"]
        F7["Family History (JSON)"]
        F8["Stress Level / Exercise"]
    end

    subgraph "Sigmoid Activation Layer"
        S1["σ(glucose, mid=110, k=0.08) × 40"]
        S2["σ(BMI, mid=27, k=0.15) × 25"]
        S3["σ(BP_sys, mid=135, k=0.06) × 35"]
        S4["σ(cholesterol, mid=220, k=0.04) × 25"]
    end

    subgraph "Framingham Age-Gender Multiplier"
        AGM["Male + Age>50 → CVD ×1.35<br/>Female + Age>50 → DM ×1.23<br/>Range: 0.8 to 1.5"]
    end

    subgraph "Feature Interaction Effects"
        INT["Smoking × Obesity → CVD +12<br/>Glucose × BP → CKD +10<br/>Stress × Smoking → HTN +8<br/>BMI × Sedentary → DM +10<br/>Cholesterol × BP → Stroke +6"]
    end

    F1 --> S3
    F2 --> S1
    F3 --> S2
    F4 --> S4
    S1 --> RAW["Raw Score Summation"]
    S2 --> RAW
    S3 --> RAW
    S4 --> RAW
    F5 --> RAW
    F7 --> RAW
    F8 --> RAW

    RAW --> AGM
    AGM --> INT
    INT --> OUT["6 Disease Scores"]
```

### Sigmoid Formula
```
score = sigmoid(feature_value, midpoint, steepness) × max_weight

sigmoid(x, m, k) = 1 / (1 + e^(-k × (x - m)))
```

**Why sigmoid?** Unlike step functions (if glucose > 126 → +40), sigmoid produces smooth continuous risk curves — glucose of 125 gives almost the same risk as 127, not a sudden cliff.

### 6 Disease Categories

| Disease | Key Features | Weights |
|---------|-------------|---------|
| Diabetes | Glucose, BMI, waist, family, exercise | Glucose ×40, BMI ×25 |
| Hypertension | BP, stress, smoking, family | BP_sys ×35, BP_dia ×20 |
| Cardiovascular | Cholesterol, BP, BMI, smoking, age | Cholesterol ×25, BP ×20 |
| Stroke | BP, smoking, alcohol, age, family | BP_sys ×30, age factor |
| CKD (Kidney) | BP, glucose, BMI, age | Glucose ×25, BP ×20 |
| Respiratory | Smoking, BMI, stress, family | Smoking ×30, obesity ×15 |

---

## Model 3: LSTM Time-Series Analysis (Branch B)

| Property | Value |
|----------|-------|
| **Type** | Recurrent Neural Network (algorithmic prototype) |
| **Input** | 7-day wearable history (5 features per day) |
| **Output** | Risk score adjustments per disease |
| **File** | `backend/ai/risk_engine.py` → `_timeseries_risk_adjustment()` |

### Architecture

```mermaid
graph TD
    subgraph "Smartwatch Input (7 days)"
        W1["❤️ Heart Rate<br/>[78, 82, 80, 85, 87]"]
        W2["😴 Sleep Hours<br/>[6.5, 5.8, 7.0, 6.2, 5.5]"]
        W3["🦶 Steps<br/>[4200, 3800, 4500, 3200, 3600]"]
        W4["🫁 SpO2 %<br/>[96, 95, 97, 95, 94]"]
        W5["💓 HRV (ms)<br/>[35, 32, 38, 30, 28]"]
    end

    subgraph "Temporal Feature Extraction"
        T1["Linear Regression Slope<br/>slope = Σ(xi-x̄)(yi-ȳ)/Σ(xi-x̄)²"]
        T2["Variability Index<br/>σ = √(Σ(x-μ)²/n)"]
        T3["Mean + Min/Max<br/>Anomaly Detection"]
    end

    subgraph "Clinical Decision Rules"
        R1["HR slope > 1.5 → CVD +7"]
        R2["HR std < 3 → Autonomic dysfunction +5"]
        R3["Avg sleep < 5h → HTN +12, Stroke +8"]
        R4["Sleep σ > 1.5h → CVD +5 (circadian disruption)"]
        R5["Avg SpO2 < 92% → Respiratory +20"]
        R6["Min SpO2 < 88% → Sleep apnea risk +12"]
        R7["HRV < 20ms → CVD +10, Stroke +5"]
        R8["Steps < 2000/day → Diabetes +12"]
    end

    W1 --> T1 --> R1
    W1 --> T2 --> R2
    W2 --> T2 --> R4
    W2 --> T3 --> R3
    W4 --> T3 --> R5
    W4 --> T3 --> R6
    W5 --> T3 --> R7
    W3 --> T3 --> R8

    R1 --> ADJ["Risk Adjustments<br/>(added to Branch A scores)"]
    R2 --> ADJ
    R3 --> ADJ
    R4 --> ADJ
    R5 --> ADJ
    R6 --> ADJ
    R7 --> ADJ
    R8 --> ADJ
```

### Key Analyses

| Analysis | Method | Clinical Meaning |
|----------|--------|-----------------|
| HR Trend | Linear regression slope | Rising HR = worsening cardiac health |
| HR Variability | Standard deviation | Low variability = autonomic dysfunction |
| Sleep Irregularity | Std dev of sleep hours | High irregularity = circadian disruption |
| SpO2 Desaturation | Min value detection | < 88% = sleep apnea risk |
| HRV Analysis | Mean HRV (ms) | < 20ms = poor autonomic function |
| Activity Level | Daily step average | < 2000 = severe sedentary risk |

---

## Model 4: GNN Population Risk (Branch C)

| Property | Value |
|----------|-------|
| **Type** | Graph Neural Network (algorithmic prototype) |
| **Input** | Community health statistics by region |
| **Output** | Regional risk adjustments + outbreak predictions |
| **File** | `backend/ai/risk_engine.py` → `_gnn_community_adjustment()` |
| **File** | `backend/ai/outbreak.py` → `generate_outbreak_predictions()` |

### Architecture

```mermaid
graph TD
    subgraph "Graph: Regions as Nodes"
        N1["📍 Chennai<br/>DM: 22%, HTN: 18%"]
        N2["📍 Coimbatore<br/>DM: 15%, HTN: 25%"]
        N3["📍 Madurai<br/>DM: 18%, HTN: 20%"]
        N1 --- N2
        N2 --- N3
        N1 --- N3
    end

    subgraph "Message Passing"
        MP["Neighbor Aggregation:<br/>If region diabetes > 20% → +8<br/>If region HTN > 25% → +8<br/>If region CVD > 15% → +8"]
    end

    N1 --> MP
    N2 --> MP
    N3 --> MP

    MP --> IND["Individual Risk<br/>Adjustment (+4 to +8<br/>per disease)"]

    subgraph "Outbreak Module (Monte Carlo)"
        MC["50 Seeded Simulations<br/>per disease × per region"]
        MC --> PROJ["30-Day Projections<br/>with 80% CI bounds"]
        PROJ --> ALERT["Alert Generation<br/>if spike > 15% in 10 days"]
    end

    MP --> MC
```

### Monte Carlo Outbreak Prediction
```
For each region × disease × time_point:
  1. Seed RNG with hash(region_name + disease + day)  → DETERMINISTIC
  2. Run 50 simulations with gaussian noise
  3. Sort results → extract median, 10th percentile, 90th percentile
  4. If 10-day projection spikes > 15% → generate alert
```

---

## Model 5: SHAP Explainability Engine

| Property | Value |
|----------|-------|
| **Type** | SHapley Additive exPlanations |
| **Based on** | Cooperative game theory (Shapley values) |
| **Output** | Feature importance + direction for each input |
| **File** | `backend/ai/explainer.py` → `generate_shap_explanations()` |

### Architecture

```mermaid
graph LR
    subgraph "Clinical Baselines"
        B1["BP: 120 mmHg"]
        B2["Glucose: 90 mg/dL"]
        B3["BMI: 22"]
        B4["Cholesterol: 200"]
        B5["Exercise: 3 hrs/wk"]
    end

    subgraph "User's Values"
        U1["BP: 135"]
        U2["Glucose: 115"]
        U3["BMI: 27.5"]
        U4["Cholesterol: 220"]
        U5["Exercise: 1.5"]
    end

    B1 --> DEV["Deviation<br/>= value - baseline"]
    U1 --> DEV

    DEV --> CONTRIB["Contribution<br/>= (dev / baseline) × 20"]
    CONTRIB --> DIR["Direction:<br/>↑ increases risk<br/>↓ decreases risk"]
    DIR --> SORT["Sort by<br/>|contribution|"]
    SORT --> OUT["Top Factors:<br/>1. Glucose ↑ risk by 5.6<br/>2. BMI ↑ risk by 5.0<br/>3. Exercise ↑ risk by 2.0<br/>4. BP ↑ risk by 2.5"]
```

### Formula
```
contribution = |user_value - baseline| / baseline × 20
direction    = "increases" if deviation is harmful, "decreases" if protective
```

---

## Model 6: Multimodal Fusion Layer

| Property | Value |
|----------|-------|
| **Type** | Weighted Average Ensemble |
| **Input** | 6 scores from Branch A + adjustments from B & C |
| **Output** | Overall risk (0-100), risk level, confidence |
| **File** | `backend/ai/risk_engine.py` → `predict_risk()` |

### Architecture

```mermaid
graph TD
    XG["🌳 Branch A: XGBoost<br/>Tabular (6 scores)"]
    LSTM["📈 Branch B: LSTM<br/>Time-Series (adjustments)"]
    GNN["🕸️ Branch C: GNN<br/>Population (adjustments)"]

    XG --> |"Base scores"| FUSE
    LSTM --> |"+/- adjustments"| FUSE
    GNN --> |"+/- adjustments"| FUSE

    FUSE["Weighted Fusion"]

    FUSE --> W["Disease Weights:<br/>Diabetes: 22%<br/>Hypertension: 22%<br/>CVD: 20%<br/>Stroke: 13%<br/>CKD: 12%<br/>Respiratory: 11%"]

    W --> OVERALL["Overall Score = Σ(score × weight)"]

    OVERALL --> LEVEL{"Classification"}
    LEVEL -->|"≥ 70"| VH["🔴 Very High"]
    LEVEL -->|"≥ 50"| HI["🟠 High"]
    LEVEL -->|"≥ 30"| MD["🟡 Moderate"]
    LEVEL -->|"< 30"| LO["🟢 Low"]

    subgraph "Confidence Calculation"
        CF["Base: 0.50<br/>+ Data completeness × 0.25<br/>+ Wearable days × 0.02 (max 0.15)<br/>+ SpO2 data: +0.03<br/>+ HRV data: +0.03<br/>+ Community data: +0.05<br/>+ Family history: +0.05<br/>─────────────────<br/>Max: 0.98"]
    end

    CF --> OVERALL
```

### Fusion Formula
```
overall_risk = Σ(disease_score[i] × weight[i])    for i in 6 diseases
confidence   = 0.50 + (fields_filled/12 × 0.25) + wearable_bonus + spo2 + hrv + community + family
risk_level   = "Very High" if ≥70, "High" if ≥50, "Moderate" if ≥30, "Low" if <30
```

---

## Layer 2: Feature Engineering Pipeline

| Derived Feature | Formula | Clinical Use |
|----------------|---------|-------------|
| `bp_trend_slope` | Linear regression on HR | Detects worsening cardiac trend |
| `sleep_irregularity_index` | σ(sleep_hours) | Circadian rhythm disruption |
| `hrv_variability_score` | σ(HRV values) | Autonomic nervous system health |
| `lifestyle_risk_index` | Composite (steps + sleep + HR) | Overall lifestyle quality 0-100 |
| `cardiac_autonomic_score` | mean(HRV) × 1.5 | Cardiac health indicator |
| `respiratory_stability` | mean(SpO2) | Lung function indicator |

---

## Technology Stack Summary

| Component | Technology | Purpose |
|-----------|-----------|---------|
| NLP Model | HuggingFace `all-MiniLM-L6-v2` | Semantic intent detection |
| Risk Engine | Sigmoid + Framingham scoring | Clinical risk prediction |
| Time-Series | Linear regression + anomaly detection | Wearable trend analysis |
| Population | Monte Carlo + message passing | Outbreak prediction |
| Explainability | SHAP (Shapley values) | Transparent AI decisions |
| Backend | FastAPI + SQLAlchemy | REST API + Database |
| Frontend | React + Vite | User interface |
| Smartwatch | Google Fit API | Real-time health data |
| Database | SQLite (dev) / PostgreSQL (prod) | Data persistence |

---

*Generated for SwasthyaRakshak AI — Hackathon 2026*
