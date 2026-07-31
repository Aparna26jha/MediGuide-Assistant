# MediGuide — Clinical Knowledge & Patient Education Assistant

> **Domain:** Healthcare · **Topic:** Clinical Knowledge and Patient Education Assistant
>
> Built to address the core engineering focus: **GenAI · Healthcare RAG · Summarisation · Safety Guardrails · FastAPI · Streamlit · Docker**

A full-stack healthcare AI assistant that searches **51 approved local documents** (clinical guidelines, insurance policies, patient education materials), retrieves the most relevant content using vector search, and then uses **Google Gemini** to generate safe, grounded, cited answers — all wrapped behind multi-layer safety guardrails.

---

## Live Features (6 Pages)

| Page | Purpose |
|---|---|
| 🩺 **MediGuide Assistant** | General Q&A — ask any healthcare question in 3 audience modes. Compare all 3 modes side-by-side. Chat history. Download answers. |
| 💊 **Prescription Analyzer** | Upload a prescription image or PDF → Gemini extracts drug/condition names → RAG generates patient education. Download analysis. |
| 🎤 **Voice Assistant** | Record your question by microphone → Gemini transcribes speech → full RAG pipeline answers it. Download answer. |
| 📋 **Appointment Prep** | Enter a condition → Gemini generates 8 smart, evidence-based questions to ask your doctor. Download questions. |
| 🔍 **Symptom Educator** | Enter symptoms → safe educational overview (never a diagnosis) with emergency detection. Download overview. |
| 📚 **Knowledge Explorer** | Browse, search, and filter all 51 approved documents by category. Read full document text. |

---

## Architecture

```
Streamlit UI (port 8501)
    │
    └──HTTP──► FastAPI (port 8000)
                    │
                    ├─ Safety Guardrails (diagnosis block · emergency redirect · PII redaction)
                    ├─ ChromaDB Vector Store (RAG retrieval)
                    ├─ Google Gemini Embeddings (gemini-embedding-001)
                    └─ Google Gemini Generation (gemini-flash-latest)
                            ├─ Text Q&A + Summarisation
                            ├─ Audio Transcription (multimodal)
                            └─ Image/PDF Analysis (multimodal)
```

---

## Business Scenario Coverage

| Business Need | How MediGuide Addresses It |
|---|---|
| Search approved clinical guidelines | RAG over `data/clinical_guidelines/` (17 documents) |
| Search insurance policies | RAG over `data/insurance_policies/` (17 documents) |
| Patient education content | RAG over `data/patient_education/` (17 documents) |
| Grounded explanations only | Gemini answers **only** from retrieved local sources + inline citations |
| Three audience modes | Clinical Staff · Patient Education · Insurance / Benefits |
| Prescription understanding | Gemini Vision extracts drugs/conditions from image or PDF, RAG explains them |
| Voice accessibility | Gemini multimodal audio transcription → full RAG pipeline |
| Appointment preparation | RAG-grounded smart questions to ask your doctor |
| Symptom education (not diagnosis) | Safe educational overview with emergency detection |
| Downloadable answers | All pages offer `.txt` download of answers, questions, and analyses |

---

## Safety Guardrails

Every request passes through a multi-layer guardrail system before Gemini is called:

1. **Hard blocks** — patterns that explicitly request diagnosis, prescribing, or self-treatment
2. **Emergency detection** — "chest pain", "can't breathe", etc. are redirected to emergency services
3. **PII redaction** — names, dates of birth, phone numbers are scrubbed from queries
4. **Grounding enforcement** — if no relevant sources are found, the system refuses to invent an answer
5. **Disclaimer attachment** — every response includes a standard medical disclaimer

---

## Core Engineering Focus Checklist

| Requirement | Implementation |
|---|---|
| ✅ **GenAI** | Google Gemini for text generation, embeddings, audio transcription, image/PDF analysis |
| ✅ **Healthcare RAG** | ChromaDB vector store · cosine similarity · 51 approved local documents |
| ✅ **Summarisation** | Optional Gemini-powered bullet-point summary on every answer |
| ✅ **Safety Guardrails** | 5-layer guardrail system (see above) |
| ✅ **FastAPI** | REST API with `/ask`, `/appointment-prep`, `/symptom-educator`, `/voice-ask`, `/analyze-prescription`, `/documents` |
| ✅ **Streamlit** | Multi-page app with dark/light mode, custom CSS, animations, `st.audio_input`, `st.navigation` |
| ✅ **Docker** | Single `Dockerfile` + `docker-compose.yml` for local development |

---

## Project Structure

```
Project77/
├── backend/
│   ├── app/
│   │   ├── config.py                  # Settings from .env
│   │   ├── main.py                    # FastAPI app + all endpoints
│   │   ├── guardrails/safety.py       # Multi-layer safety guardrails
│   │   ├── models/schemas.py          # Pydantic request/response models
│   │   ├── rag/knowledge.py           # ChromaDB + Gemini embeddings (RAG core)
│   │   └── services/
│   │       ├── gemini.py              # Gemini text, audio, summary generation
│   │       └── prescription.py        # Prescription image/PDF analysis
│   └── requirements.txt
├── frontend/
│   ├── app.py                         # st.navigation router (6 pages)
│   ├── pages/
│   │   ├── main_assistant.py          # 🩺 MediGuide Assistant
│   │   ├── Prescription_Analyzer.py   # 💊 Prescription Analyzer
│   │   ├── Speech_to_Text.py          # 🎤 Voice Assistant
│   │   ├── Appointment_Prep.py        # 📋 Appointment Prep
│   │   ├── Symptom_Educator.py        # 🔍 Symptom Educator
│   │   └── Knowledge_Explorer.py      # 📚 Knowledge Explorer
│   └── requirements.txt
├── data/
│   ├── clinical_guidelines/           # 17 markdown documents
│   ├── insurance_policies/            # 17 markdown documents
│   └── patient_education/             # 17 markdown documents
├── scripts/start.sh                   # Start backend + frontend together
├── Dockerfile
├── docker-compose.yml
├── render.yaml                        # Render Blueprint for deployment
└── .env.example                       # Environment variable template
```

---

## Local Setup

### Prerequisites
- Python 3.10+
- A Google Gemini API key ([get one free](https://aistudio.google.com/))

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/Aparna26jha/MediGuide-Assistant.git
cd MediGuide-Assistant

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 3. Install all dependencies
pip install -r backend/requirements.txt -r frontend/requirements.txt

# 4. Set up your environment variables
cp .env.example .env
# Open .env and replace YOUR_KEY_HERE with your actual Gemini API key

# 5. Start both servers (backend + frontend)
bash scripts/start.sh
```

Then open **http://localhost:8501** in your browser.

---

## Docker (Alternative)

```bash
# Build and run with Docker Compose
cp .env.example .env          # fill in GEMINI_API_KEY
docker-compose up --build
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check + indexing status |
| `POST` | `/ask` | Main RAG Q&A |
| `POST` | `/appointment-prep` | Generate doctor questions for a condition |
| `POST` | `/symptom-educator` | Safe educational overview for symptoms |
| `POST` | `/voice-ask` | Audio transcription + RAG answer |
| `POST` | `/analyze-prescription` | Prescription image/PDF analysis |
| `GET` | `/documents` | List all 51 indexed documents |
| `POST` | `/reindex` | Force re-index the knowledge base |

Full interactive docs at **http://localhost:8000/docs** when running locally.

---

## Deployment on Render

This project includes a `render.yaml` Blueprint for one-click deployment.

### Steps
1. Push this repository to GitHub (see below)
2. Go to [render.com](https://render.com) → **New +** → **Blueprint**
3. Select this repository (`MediGuide-Assistant`)
4. Render reads `render.yaml` and creates the web service automatically
5. Add your environment variable: `GEMINI_API_KEY` = your key
6. Click **Apply** — wait ~5 minutes for the build
7. Your live URL will be shown once deployment is complete

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | ✅ Yes | — | Your Google Gemini API key |
| `GEMINI_MODEL` | No | `gemini-flash-latest` | Gemini model for generation |
| `EMBEDDING_MODEL` | No | `gemini-embedding-001` | Gemini model for embeddings |
| `FRONTEND_API_URL` | No | `http://localhost:8000` | Backend URL for the frontend |

---

## Knowledge Base

51 Markdown documents across 3 categories:

**Clinical Guidelines (17):** hypertension, diabetes management, antibiotic stewardship, lipid management, ASCVD risk, CKD, heart failure, COPD, asthma, obesity, mental health, COVID-19, preventive screenings, sepsis, stroke, atrial fibrillation, pain management

**Insurance Policies (17):** preventive care coverage, prior authorization, emergency vs urgent care, mental health parity, prescription drug tiers, specialist referrals, out-of-pocket limits, telehealth coverage, durable medical equipment, maternity care, chronic disease management, appeals process, network coverage, annual wellness visits, lab/imaging coverage, discharge planning, coordination of benefits

**Patient Education (17):** high blood pressure, type 2 diabetes, high cholesterol, asthma, COPD, heart failure, understanding lab results, medication adherence, nutrition basics, physical activity, managing stress, smoking cessation, understanding your insurance, preparing for surgery, post-discharge care, understanding prescriptions, preventive health visits

---

## Author

**Aparna Jha**
