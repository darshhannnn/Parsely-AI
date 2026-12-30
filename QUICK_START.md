# Quick Start - Parsely AI API & Webhook Setup

## 1. Install Dependencies

```bash
pip install -r requirements.txt
```

## 2. Configure Environment Variables

Copy the example environment file and set your keys:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
HACKATHON_API_TOKEN=your_secure_hackathon_token_here
LLM_MODEL=gemini-2.0-flash
```

## 3. Start the API Server

**Option A — Unified API (recommended, includes `/hackrx/run`, `/hackrx/upload`, `/process`, `/process_claim`, `/ui`, `/demo`):**

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

**Option B — Dedicated Hackathon Webhook Server:**

```bash
python start_hackathon_api.py
# or
python main.py
```

Available local URLs:
- Health Check: `http://localhost:8000/health`
- Swagger API Docs: `http://localhost:8000/docs`
- Web Testing UI: `http://localhost:8000/ui`
- Landing & File Upload Demo UI: `http://localhost:8000/demo`
- Main Webhook Endpoint: `POST http://localhost:8000/hackrx/run`

## 4. Expose Locally via Ngrok (Optional)

```bash
ngrok http 8000
```

Your public webhook URL will be:

```text
https://<your-ngrok-domain>/hackrx/run
```

## 5. Test Your Setup

### Health Check

```bash
curl http://localhost:8000/health
```

### Webhook Request

```bash
curl -X POST "http://localhost:8000/hackrx/run" \
  -H "Authorization: Bearer $HACKATHON_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "documents": "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf",
    "questions": ["What is this document about?"]
  }'
```

### Automated Validation

```bash
API_BASE_URL=http://localhost:8000 python validate_hackathon_requirements.py
```

### Run Test Suite & Retrieval Benchmark

```bash
python -m pytest tests --ignore=tests/integration
python eval/run_eval.py
```
