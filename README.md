# RAG Quiz System

An adaptive quiz system that turns any lecture text into a personalized quiz.

## Architecture
- **Text Processing** — cleaning, tokenisation (local)
- **Topic Segmentation** — TextTiling algorithm (local)
- **Concept Extraction** — keyphrase + Bloom classification (local)
- **Vector Index** — TF-IDF + SVD / sentence-transformers (local)
- **Quiz Generation** — RAG-grounded via Claude API
- **Answer Evaluation** — vector geometry (local)
- **Socratic Tutor** — finite-state machine (local)
- **Bayesian Knowledge Tracing** — BKT model (local)

## Setup

### Backend (Flask)
```bash
cd rag_quiz_system
pip install flask flask-cors numpy nltk
cp .env.example .env        # add your ANTHROPIC_API_KEY
python api.py
```

### Frontend (React)
```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000