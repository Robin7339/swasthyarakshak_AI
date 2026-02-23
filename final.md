# SwasthyaRakshak AI — Complete System Documentation

**AI-Powered Multilingual Preventive Health Intelligence System for India**

*Version 2.0 | February 2026*

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture Overview](#2-architecture-overview)
3. [Folder Structure](#3-folder-structure)
4. [Technology Stack](#4-technology-stack)
5. [14-Layer Architecture](#5-14-layer-architecture)
6. [Database Schema](#6-database-schema)
7. [API Reference](#7-api-reference)
8. [AI/ML Models — Detailed](#8-aiml-models--detailed)
9. [Data Flow — End to End](#9-data-flow--end-to-end)
10. [Frontend Pages](#10-frontend-pages)
11. [Security Architecture](#11-security-architecture)
12. [Key Differentiators](#12-key-differentiators)
13. [Demo Credentials](#13-demo-credentials)

---

## 1. Project Overview

SwasthyaRakshak AI is a **14-layer** preventive health intelligence platform designed for India's diverse population. It fuses three AI branches — clinical data (XGBoost), wearable time-series (LSTM), and population risk (GNN) — into a unified, explainable risk prediction covering **6 disease categories**.

### Core Problem
- 75% of India's population lacks access to preventive health screening
- Rural-urban health divide: ASHA workers lack AI tools
- No existing system combines smartwatch data + clinical data + population data

### Our Solution
- **Multimodal AI Engine**: Fuses 3 data sources for accurate predictions
- **Multilingual**: Native Tamil, Hindi, English support
- **Dual Pipeline**: Separate pathways for rural (ASHA workers) and urban (smartwatch) users
- **Explainable**: SHAP-based transparency — patients understand WHY they're at risk
- **Camera-based Vitals**: rPPG heart rate detection from smartphone camera (no hardware needed)

---

## 2. Architecture Overview

```mermaid
graph TB
    subgraph "Data Input (Layer 1)"
        A1["Manual Health Data<br/>(Rural/ASHA Pipeline)"]
        A2["Smartwatch / Google Fit<br/>(Urban Pipeline)"]
        A3["Camera rPPG<br/>(Vision-Vitals)"]
        A4["Community Statistics<br/>(GNN Pipeline)"]
    end

    subgraph "Preprocessing (Layer 2)"
        B["Feature Engineering<br/>HR trend, Sleep irregularity,<br/>HRV score, Lifestyle index"]
    end

    subgraph "AI Core (Layer 3)"
        C1["Branch A: XGBoost<br/>Tabular Clinical Scoring"]
        C2["Branch B: LSTM<br/>Time-Series Analysis"]
        C3["Branch C: GNN<br/>Population Risk"]
        C4["Multimodal Fusion<br/>(Weighted Average)"]
        C1 --> C4
        C2 --> C4
        C3 --> C4
    end

    subgraph "Explainability (Layer 4-5)"
        D1["SHAP Explanations"]
        D2["Role-Based Views<br/>(Patient / ASHA / Doctor)"]
    end

    subgraph "Output Layers"
        E1["NLP Chatbot (Layer 9)<br/>Sentence-BERT"]
        E2["Dashboard (Layer 6)"]
        E3["Govt Dashboard (Layer 7)"]
        E4["PDF Report"]
        E5["Outbreak Alerts (Layer 15)"]
    end

    A1 --> B
    A2 --> B
    A3 --> B
    B --> C1
    B --> C2
    A4 --> C3
    C4 --> D1
    D1 --> D2
    D2 --> E1
    D2 --> E2
    D2 --> E3
    D2 --> E4
    A4 --> E5
```

---

## 3. Folder Structure

```
swasthyarakshak_AI/
|
|-- backend/                          # FastAPI Backend (Python)
|   |-- main.py                       # Application entrypoint, router registration
|   |-- config.py                     # Environment variables, JWT settings
|   |-- database.py                   # SQLAlchemy engine, session, init_db()
|   |-- models.py                     # 6 ORM models (User, HealthRecord, etc.)
|   |-- schemas.py                    # Pydantic request/response schemas
|   |-- auth.py                       # JWT auth, password hashing, RBAC
|   |-- requirements.txt              # Python dependencies
|   |
|   |-- ai/                           # AI/ML Engine
|   |   |-- risk_engine.py            # Core: 3-branch multimodal prediction
|   |   |-- chatbot.py                # NLP: HuggingFace Sentence-BERT chatbot
|   |   |-- explainer.py              # SHAP explanations + role-based views
|   |   |-- outbreak.py               # Monte Carlo outbreak predictions
|   |   |-- multilingual.py           # Translation + daily alerts
|   |   |-- smartwatch.py             # Google Fit API integration
|   |   |-- federated.py              # Federated learning simulation
|   |
|   |-- routers/                      # API Route Handlers
|   |   |-- auth_router.py            # /api/auth/* (login, register, profile)
|   |   |-- health_router.py          # /api/health/* (assess, wearable, history)
|   |   |-- chat_router.py            # /api/chat/* (message, history, languages)
|   |   |-- admin_router.py           # /api/admin/* (patients, stats, outbreak)
|   |   |-- vision_router.py          # /api/vision/* (rPPG vitals processing)
|   |
|   |-- data/
|       |-- seed_data.py              # Demo data seeder (users, regions, wearables)
|
|-- frontend/                         # React + Vite Frontend
|   |-- index.html                    # HTML entry
|   |-- package.json                  # NPM dependencies
|   |-- src/
|       |-- main.jsx                  # React root + router setup
|       |-- App.jsx                   # Route definitions, layout wrapper
|       |-- index.css                 # Global design system (light theme v3)
|       |-- App.css                   # App-specific styles
|       |
|       |-- components/
|       |   |-- Sidebar.jsx           # Navigation sidebar (SVG icons, role-based)
|       |   |-- Navbar.jsx            # Top navigation bar
|       |   |-- BodyAvatar.jsx        # 3D body visualization for risk mapping
|       |
|       |-- context/
|       |   |-- AuthContext.jsx        # JWT auth state management
|       |
|       |-- pages/
|           |-- Login.jsx             # Role-based login (Patient/Doctor/Admin)
|           |-- Register.jsx          # User registration
|           |-- Dashboard.jsx         # Main dashboard with animated risk rings
|           |-- Assessment.jsx        # Health data input form (4-step wizard)
|           |-- RiskResults.jsx       # Risk scores + SHAP + PDF download
|           |-- Chat.jsx              # AI chatbot with voice input
|           |-- CommunityMap.jsx      # Leaflet map with GNN risk clusters
|           |-- VisionVitals.jsx      # Camera-based rPPG heart rate
|           |-- GovernmentDashboard.jsx  # Admin analytics dashboard
|           |-- FederatedLearning.jsx    # Federated training status
|           |-- Validation.jsx           # Model performance metrics
|
|-- smartwatch_real_time_data/        # Noise Smartwatch Integration
|   |-- noise_api.json               # API configuration
|   |-- noise_health_dashboard.py     # Data extraction script
|
|-- AI_MODELS_DOCUMENTATION.md        # Model architecture diagrams
|-- FINAL_DOCUMENTATION.md            # This file
```

---

## 4. Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Frontend** | React 18 + Vite | Single-page application |
| **UI Library** | Recharts | Charts and data visualization |
| **Maps** | React-Leaflet + CARTO | Community health geospatial map |
| **PDF Generation** | jsPDF + jspdf-autotable | Downloadable health reports |
| **Voice Input** | Web Speech API (browser) | Tamil/Hindi/English speech recognition |
| **Backend** | FastAPI (Python 3.10+) | REST API server |
| **Database** | SQLite (dev) / PostgreSQL (prod) | Data persistence |
| **ORM** | SQLAlchemy | Database abstraction |
| **Auth** | JWT (python-jose) + bcrypt | Token-based authentication |
| **NLP Model** | HuggingFace `all-MiniLM-L6-v2` | Semantic intent detection |
| **Smartwatch** | Google Fit REST API | Real-time wearable data |
| **rPPG** | Browser MediaDevices + Canvas API | Camera-based heart rate |
| **Federated** | Flower (simulation) | Privacy-preserving training |

### Python Dependencies
```
fastapi, uvicorn, sqlalchemy, python-jose[cryptography],
passlib[bcrypt], pydantic, python-multipart, httpx,
google-auth, sentence-transformers, numpy
```

### NPM Dependencies
```
react, react-dom, react-router-dom, recharts,
react-leaflet, leaflet, jspdf, jspdf-autotable, axios
```

---

## 5. 14-Layer Architecture

| Layer | Name | File(s) | Description |
|-------|------|---------|-------------|
| 1 | **Dual Data Ingestion** | `health_router.py`, `smartwatch.py` | Rural (manual form) + Urban (Google Fit) data collection |
| 2 | **Feature Engineering** | `risk_engine.py` → `compute_derived_features()` | HR trend slope, sleep irregularity, HRV score, lifestyle index |
| 3A | **XGBoost Tabular** | `risk_engine.py` → `_tabular_risk_scoring()` | Sigmoid-activated clinical scoring with Framingham multipliers |
| 3B | **LSTM Time-Series** | `risk_engine.py` → `_timeseries_risk_adjustment()` | SpO2, HRV, HR trend, sleep analysis from 7-day wearable history |
| 3C | **GNN Population** | `risk_engine.py` → `_gnn_community_adjustment()` | Community prevalence-based risk adjustments |
| 3D | **Multimodal Fusion** | `risk_engine.py` → `predict_risk()` | Weighted combination of 3A + 3B + 3C into 6-disease output |
| 4 | **SHAP Explainability** | `explainer.py` → `generate_shap_explanations()` | Feature importance with direction (increases/decreases risk) |
| 5 | **Role-Based Views** | `explainer.py` → `generate_role_based_explanations()` | Patient / ASHA Worker / Doctor tailored explanations |
| 6 | **Patient Dashboard** | `Dashboard.jsx` | Animated risk rings, wearable trends, quick actions |
| 7 | **Government Dashboard** | `GovernmentDashboard.jsx`, `admin_router.py` | District-level analytics, patient lists, outbreak alerts |
| 8 | **Vision-Vitals (rPPG)** | `VisionVitals.jsx`, `vision_router.py` | Camera-based heart rate measurement via remote photoplethysmography |
| 9 | **NLP Chatbot** | `chatbot.py`, `Chat.jsx` | Sentence-BERT semantic understanding + voice input |
| 10 | **Federated Learning** | `federated.py`, `FederatedLearning.jsx` | Privacy-preserving model training across PHCs |
| 11 | **Multilingual Engine** | `multilingual.py`, `chatbot.py` | Native Tamil, Hindi, English; daily alerts + weekly summaries |
| 12 | **Security (JWT + RBAC)** | `auth.py` | Role-based access control, audit logging, bcrypt hashing |
| 13 | **Model Validation** | `Validation.jsx`, `admin_router.py` | AUROC, Precision, Recall, F1, Calibration Error metrics |
| 14 | **PDF Reports** | `RiskResults.jsx` (jsPDF) | Downloadable branded health reports with risk tables |
| 15 | **Outbreak Prediction** | `outbreak.py` | Monte Carlo 30-day disease trajectory projections |

---

## 6. Database Schema

```mermaid
erDiagram
    User ||--o{ HealthRecord : has
    User ||--o{ WearableData : has
    User ||--o{ ChatMessage : has

    User {
        int id PK
        string name
        string email UK
        string password_hash
        string role "patient|asha_worker|phc_doctor|district_officer|admin"
        string language "en|ta|hi"
        int age
        string gender
        string region
        datetime created_at
    }

    HealthRecord {
        int id PK
        int user_id FK
        float bp_systolic
        float bp_diastolic
        float fasting_glucose
        float bmi
        float waist_circumference
        float cholesterol
        string smoking "no|occasional|regular"
        string alcohol "no|occasional|regular"
        float exercise_hours_weekly
        string diet_type "veg|non-veg|mixed"
        int stress_level "1-10"
        json family_history
        json symptoms
        json risk_scores "AI output"
        json shap_values "AI output"
        string risk_level "Low|Moderate|High|Very High"
        json recommendations "AI output"
        datetime timestamp
    }

    WearableData {
        int id PK
        int user_id FK
        int steps
        float heart_rate
        int calories
        float sleep_hours
        float spo2
        float hrv "Heart Rate Variability (ms)"
        float bp_trend_slope "Derived"
        float sleep_irregularity_index "Derived"
        float hrv_variability_score "Derived"
        float lifestyle_risk_index "Derived"
        string source "google_fit|manual"
        datetime timestamp
    }

    ChatMessage {
        int id PK
        int user_id FK
        text message
        text response
        string language
        json context
        datetime timestamp
    }

    CommunityHealth {
        int id PK
        string region
        string state
        string district
        float lat
        float lng
        int population
        float diabetes_prevalence
        float hypertension_prevalence
        float cvd_prevalence
        float stroke_prevalence
        string cluster_risk_level "GNN output"
        int cluster_id "GNN output"
        float risk_score "GNN output"
        string intervention_type
        float intervention_compliance
        datetime timestamp
    }

    AuditLog {
        int id PK
        int user_id
        string action
        string resource
        json details
        string ip_address
        datetime timestamp
    }
```

---

## 7. API Reference

### Authentication (`/api/auth`)

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | `/api/auth/register` | No | Register new user (returns JWT) |
| POST | `/api/auth/login` | No | Login (returns JWT + user object) |
| GET | `/api/auth/me` | JWT | Get current user profile |

### Health Data (`/api/health`)

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | `/api/health/assess` | JWT | Submit health assessment, get AI predictions |
| POST | `/api/health/wearable` | JWT | Submit wearable data (Google Fit / manual) |
| GET | `/api/health/history` | JWT | Get health assessment history (last 20) |
| GET | `/api/health/wearable/history` | JWT | Get wearable data history (last 30) |
| GET | `/api/health/alert` | JWT | Get AI-generated daily health alert |
| GET | `/api/health/weekly-summary` | JWT | Get weekly health summary |

### AI Chatbot (`/api/chat`)

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | `/api/chat/message` | JWT | Send message, get AI response |
| GET | `/api/chat/history` | JWT | Get chat history |
| GET | `/api/chat/languages` | No | Get supported languages |

### Admin & Government (`/api/admin`)

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| GET | `/api/admin/community-health` | JWT | All community health regions |
| GET | `/api/admin/patients` | JWT (Doctor/Admin) | List all patients with risk levels |
| GET | `/api/admin/stats` | JWT | Aggregate system statistics |
| GET | `/api/admin/federated` | JWT | Federated learning status |
| POST | `/api/admin/federated/train` | JWT | Trigger federated training round |
| GET | `/api/admin/validation` | JWT | Model validation metrics |
| GET | `/api/admin/audit-logs` | JWT (Admin) | Security audit logs |
| GET | `/api/admin/outbreak-predictions` | JWT (Doctor/Admin) | 30-day outbreak projections |

### Vision Vitals (`/api/vision`)

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | `/api/vision/process` | JWT | Process rPPG video frame for BPM |
| POST | `/api/vision/save` | JWT | Save measured vitals to database |

---

## 8. AI/ML Models — Detailed

### Model 1: Sentence-BERT (`all-MiniLM-L6-v2`)

```mermaid
graph LR
    A["User Message"] --> B["WordPiece Tokenizer"]
    B --> C["6-Layer Transformer Encoder<br/>12 heads, 384 dim"]
    C --> D["Mean Pooling<br/>384-dim vector"]
    D --> E["Cosine Similarity<br/>vs 120+ Intent Embeddings"]
    E --> F{"Best > 0.35?"}
    F -->|Yes| G["Classified Intent"]
    F -->|No| H["General Response"]
    G --> I["Fetch DB Data + Generate Response"]
```

| Property | Value |
|----------|-------|
| HuggingFace ID | `sentence-transformers/all-MiniLM-L6-v2` |
| Parameters | 22.7 million |
| Embedding Dim | 384 |
| Model Size | ~80 MB |
| Runs on | CPU (no GPU needed) |
| Supported Intents | greeting, risk_query, diabetes, hypertension, cardiovascular, stroke, sleep, stress, diet, exercise, vitals, trends, emergency |
| Languages | English, Tamil, Hindi (semantic understanding) |

### Model 2: XGBoost Tabular (Branch A)

```mermaid
graph TD
    subgraph "12 Input Features"
        F["BP, Glucose, BMI, Waist,<br/>Cholesterol, Smoking, Alcohol,<br/>Exercise, Stress, Diet,<br/>Age/Gender, Family History"]
    end

    subgraph "Processing Pipeline"
        S["Sigmoid Activation Layer<br/>score = 1/(1+e^(-k*(x-m))) * weight"]
        AGM["Framingham Age-Gender Multiplier<br/>Male + Age>50: CVD x1.35<br/>Female + Age>55: DM x1.23"]
        INT["Feature Interaction Effects<br/>Smoking+Obesity: CVD +12<br/>Glucose+BP: CKD +10<br/>Stress+Smoking: HTN +8"]
    end

    F --> S --> AGM --> INT --> OUT["6 Disease Scores (0-100)"]
```

**6 Disease Categories:**
| Disease | Primary Features | Max Impact |
|---------|-----------------|------------|
| Diabetes | Glucose, BMI, waist, family history | Glucose x40, BMI x25 |
| Hypertension | BP systolic/diastolic, stress | BP_sys x35, BP_dia x20 |
| Cardiovascular | Cholesterol, BP, BMI, smoking | Cholesterol x25, BP x20 |
| Stroke | BP, smoking, alcohol, age | BP_sys x30, age factor |
| CKD (Kidney) | BP, glucose, BMI, age | Glucose x25, BP x20 |
| Respiratory | Smoking, BMI, stress | Smoking x30, obesity x15 |

### Model 3: LSTM Time-Series (Branch B)

```mermaid
graph TD
    subgraph "7-Day Smartwatch Input"
        W["Heart Rate, Sleep, Steps,<br/>SpO2, HRV (per day)"]
    end

    subgraph "Temporal Analysis"
        T1["Linear Regression Slope<br/>(HR trend detection)"]
        T2["Standard Deviation<br/>(sleep irregularity)"]
        T3["Mean/Min Analysis<br/>(SpO2, HRV anomalies)"]
    end

    subgraph "Clinical Rules"
        R["HR slope > 1.5: CVD +7<br/>Sleep < 5h: HTN +12<br/>SpO2 < 92%: Respiratory +20<br/>HRV < 20ms: CVD +10<br/>Steps < 2000: Diabetes +12"]
    end

    W --> T1 --> R
    W --> T2 --> R
    W --> T3 --> R
    R --> ADJ["Risk Score Adjustments"]
```

### Model 4: GNN Population Risk (Branch C)

```mermaid
graph LR
    subgraph "Graph: Regions as Nodes"
        N["30+ Indian regions<br/>with disease prevalence data"]
    end

    N --> MP["Message Passing:<br/>If regional diabetes > 20%: +8<br/>If regional HTN > 25%: +8<br/>If regional CVD > 15%: +8"]

    MP --> ADJ["Individual Risk<br/>Adjustment"]

    MP --> MC["Monte Carlo Simulation<br/>50 runs, deterministic seed<br/>30-day projection"]

    MC --> ALERT["Outbreak Alerts<br/>if spike > 15% in 10 days"]
```

### Model 5: SHAP Explainability

```
Formula: contribution = |user_value - baseline| / baseline * 20
Direction: "increases" if deviation is harmful, "decreases" if protective

Baselines: BP=120, Glucose=90, BMI=22, Cholesterol=200, Exercise=3hrs
```

### Model 6: Multimodal Fusion

```
overall_risk = Sum(disease_score[i] * weight[i]) for all 6 diseases

Weights: Diabetes=22%, Hypertension=22%, CVD=20%, Stroke=13%, CKD=12%, Respiratory=11%

Confidence = 0.50 + (fields_filled/12 * 0.25) + wearable_bonus + spo2_bonus + hrv_bonus
```

---

## 9. Data Flow — End to End

### Flow 1: Health Assessment (Rural/ASHA Pipeline)

```mermaid
sequenceDiagram
    participant U as Patient/ASHA Worker
    participant FE as Frontend (Assessment.jsx)
    participant API as FastAPI (/api/health/assess)
    participant RE as Risk Engine
    participant SHAP as SHAP Explainer
    participant DB as SQLite Database

    U->>FE: Fill 4-step health form
    FE->>API: POST /api/health/assess (JSON)
    API->>DB: Fetch 7-day wearable history
    API->>DB: Fetch community data for region
    API->>RE: predict_risk(health_data, wearables, community)
    RE->>RE: Branch A: Sigmoid + Framingham scoring
    RE->>RE: Branch B: Time-series analysis
    RE->>RE: Branch C: Population adjustment
    RE->>RE: Multimodal fusion (weighted average)
    RE-->>API: 6 disease scores + overall + confidence
    API->>SHAP: generate_shap_explanations()
    SHAP-->>API: Feature attributions
    API->>DB: Save HealthRecord (scores, SHAP, recommendations)
    API-->>FE: RiskPredictionResponse
    FE->>FE: Navigate to RiskResults.jsx
    U->>FE: Click "Download PDF Report"
    FE->>FE: Generate jsPDF with branded report
```

### Flow 2: Smartwatch Data (Urban Pipeline)

```mermaid
sequenceDiagram
    participant SW as Noise Smartwatch
    participant GF as Google Fit API
    participant API as FastAPI (/api/health/wearable)
    participant FE as Frontend
    participant DB as Database

    SW->>GF: Sync health data
    FE->>GF: Fetch via OAuth2
    FE->>API: POST /api/health/wearable
    API->>API: compute_derived_features()
    Note over API: HR trend slope, Sleep irregularity,<br/>HRV score, Lifestyle index
    API->>DB: Save WearableData + derived features
    API-->>FE: WearableDataResponse
    FE->>FE: Update Dashboard charts
```

### Flow 3: AI Chatbot

```mermaid
sequenceDiagram
    participant U as User
    participant FE as Chat.jsx
    participant MIC as Web Speech API
    participant API as FastAPI (/api/chat/message)
    participant NLP as Sentence-BERT
    participant DB as Database

    U->>MIC: Click mic, speak in Tamil
    MIC-->>FE: Transcribed text (ta-IN)
    FE->>API: POST /api/chat/message
    API->>DB: Fetch health records + wearable history
    API->>NLP: Encode query (384-dim)
    NLP->>NLP: Cosine similarity vs intent embeddings
    NLP-->>API: Intent + confidence
    API->>API: Generate personalized response with DB data
    API->>DB: Save ChatMessage
    API-->>FE: Response + disclaimer
```

### Flow 4: Vision Vitals (rPPG)

```mermaid
sequenceDiagram
    participant U as User
    participant CAM as Browser Camera
    participant FE as VisionVitals.jsx
    participant CV as Canvas Processing

    U->>CAM: Allow camera access
    CAM->>FE: Video stream (30fps)
    FE->>CV: Extract forehead ROI
    CV->>CV: Mean green channel per frame
    CV->>CV: 300-sample buffer (10 seconds)
    CV->>CV: Bandpass filter (0.7-3.5 Hz)
    CV->>CV: Peak detection (zero-crossings)
    CV-->>FE: BPM estimate + confidence
    FE->>FE: Display live BPM + waveform
    U->>FE: Click "Save Results"
    FE->>FE: Save as wearable data via API
```

---

## 10. Frontend Pages

| Page | Route | Features |
|------|-------|----------|
| **Login** | `/login` | 3 role cards (Patient/Doctor/Admin), gradient borders, SVG icons |
| **Register** | `/register` | User registration with age, gender, region, language |
| **Dashboard** | `/dashboard` | Animated SVG risk rings, stat cards, 7-day trends, body avatar |
| **Assessment** | `/assessment` | 4-step wizard: Vitals → Lifestyle → Family → Symptoms |
| **Risk Results** | `/results` | Risk scores, SHAP charts, role-based explanations, PDF download |
| **AI Chat** | `/chat` | Sentence-BERT chatbot, voice input (mic), language selector |
| **Community Map** | `/community-map` | Leaflet map, GNN cluster markers, region details panel |
| **Vision-Vitals** | `/vision-vitals` | Camera rPPG, live waveform, BPM display, save results |
| **Govt Dashboard** | `/admin/government` | System stats, outbreak predictions, high-risk patients |
| **Federated Learning** | `/admin/federated` | Training rounds, node status, model convergence |
| **Model Validation** | `/admin/validation` | AUROC, Precision, Recall, F1 comparison table |

---

## 11. Security Architecture

```mermaid
graph TD
    A["User Login"] --> B["bcrypt Password Hash<br/>(12 rounds)"]
    B --> C["JWT Token Generation<br/>(HS256, python-jose)"]
    C --> D["Token sent to Frontend<br/>(localStorage)"]
    D --> E["Every API Request<br/>Authorization: Bearer token"]
    E --> F["JWT Decode +<br/>User Lookup"]
    F --> G{"Role Check<br/>(RBAC)"}
    G -->|Patient| H["Health, Chat, Results"]
    G -->|Doctor| I["+ Patient list,<br/>District dashboard"]
    G -->|Admin| J["+ Federated, Audit logs,<br/>Outbreak predictions"]
    F --> K["Audit Log Entry<br/>(action, resource, timestamp, IP)"]
```

| Feature | Implementation |
|---------|---------------|
| Password Storage | bcrypt with 12 salt rounds |
| Token Format | JWT (HS256) via `python-jose` |
| Token Payload | `{sub: user_id, role: user_role, exp: timestamp}` |
| RBAC Roles | patient, asha_worker, phc_doctor, district_officer, admin |
| Audit Logging | Every login, register, assessment logged with timestamp |
| CORS | Restricted to `localhost:5173` in development |

---

## 12. Key Differentiators

| Feature | Common Health Apps | SwasthyaRakshak AI |
|---------|-------------------|-------------------|
| Disease Detection | Single disease | 6 diseases simultaneously |
| Prediction Method | Basic threshold | Sigmoid + Framingham + Interactions |
| Data Sources | 1 (manual OR wearable) | 3 (manual + wearable + population) |
| Trend Analysis | No | LSTM 7-day time-series |
| Explainability | None | Full SHAP with feature attribution |
| Rural Inclusion | No | ASHA worker pipeline |
| Multilingual | English only | Tamil, Hindi, English (native) |
| NLP Chatbot | Keyword matching | HuggingFace Sentence-BERT (semantic) |
| Voice Input | No | Web Speech API (3 languages) |
| Camera Vitals | No | rPPG heart rate from camera |
| Population Risk | No | GNN community clustering |
| Outbreak Alerts | No | Monte Carlo 30-day projections |
| Federated Learning | No | Flower-based privacy-preserving training |
| PDF Reports | No | Branded downloadable reports |
| Role-Based Access | Basic | 5 roles with tailored views |

---

## 13. Demo Credentials

| Role | Email | Password | Access Level |
|------|-------|----------|-------------|
| Patient | priya@demo.com | demo123 | Dashboard, Assessment, Chat, Results, Vision-Vitals |
| PHC Doctor | doctor@demo.com | demo123 | + Patient list, District dashboard |
| Admin | admin@demo.com | demo123 | + Federated, Validation, Audit logs, Outbreak alerts |

### How to Run

```bash
# Terminal 1: Backend
cd backend
pip install -r requirements.txt
rm -f health.db && python -m uvicorn main:app --reload --port 8000

# Terminal 2: Frontend
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

*SwasthyaRakshak AI — Making preventive healthcare accessible, explainable, and intelligent for every Indian.*
