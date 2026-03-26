# Agentic Fruit Disease Detection (FastAPI + Groq Vision)

An agentic web app where users upload fruit images (and optionally leaf images) to detect diseases and check whether fruit is safe to eat.

## Features

- FastAPI backend in Python
- Upload fruit image and optional leaf image
- Agent-by-agent processing timeline shown in UI
- Groq Vision LLM analysis with structured JSON output
- Final recommendation: disease, confidence, severity, eatability, actions

## Quick Start (Python)

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment:
   - Copy `.env.example` to `.env`
   - Add your `GROQ_API_KEY`
   - Set working model candidates if your account doesn't support the default:
     - `GROQ_VISION_MODELS=llama-3.2-90b-vision-preview,llama-3.2-11b-vision-preview`
     - `GROQ_TEXT_MODELS=llama-3.3-70b-versatile,llama-3.1-8b-instant`
4. Run app:
   ```bash
   uvicorn main:app --reload --port 3000
   ```
   On Windows/OneDrive setups, use this for more stable hot reload:
   ```powershell
   $env:WATCHFILES_FORCE_POLLING='true'
   .venv\Scripts\python.exe -m uvicorn main:app --reload --port 3000 --reload-delay 0.8
   ```
5. Open:
   - `http://localhost:3000`

## API

### `POST /api/analyze`

FormData fields:
- `fruitImage` (required)
- `leafImage` (optional)

Returns:
- `summary`
- `agentOutputs` (each stage output)
- `timeline` (step-by-step status text for UI)

### `GET /api/health`

Returns backend status, active model name, model candidate lists, and whether `GROQ_API_KEY` is configured.

## Notes

- If `GROQ_API_KEY` is missing, app runs in demo mode with sample analysis output.
- This is an AI assistant for screening only, not a certified plant pathology diagnosis.
- For high-value crops or severe symptoms, consult an agricultural expert.
