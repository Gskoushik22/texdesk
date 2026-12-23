# TexDesk – AI order desk for textile MSMEs

Small garment and textile businesses in Tiruppur and Coimbatore take orders through
WhatsApp chats, voice notes and handwritten purchase orders, in Tamil, English and
Tanglish. Orders get lost, quantities change mid-thread, and nobody knows what ships
this week. TexDesk is an LLM agent that reads those messages, records orders in a real
database, catches conflicts, and answers the owner's questions.

```
WhatsApp / Telegram / photo / voice
        │
        ▼
  FastAPI  ──►  OCR (Tesseract → Tamil TrOCR)  ──►  Order agent (Gemini, tool calling)
                                                      │  find_buyer · search_orders
                                                      │  create_order · update_order · flag_issue
                                                      ▼
                                       SQLite/Postgres  ◄── business rules in code
                                                      │   (duplicates, past dates,
                                                      ▼    quantity changes)
                                            Dashboard + "Needs attention"
```

Key design choice: the LLM decides *what* to do, but every write goes through tools
that enforce business rules in plain Python. The model can't silently invent a date
or overwrite a quantity; risky changes create flags for a human.

## Run it

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...        # free key: https://aistudio.google.com/apikey
uvicorn app.main:app --reload    # open http://localhost:8000
pytest -q                        # tests run offline with a scripted model
```

For Tamil OCR: `sudo apt install tesseract-ocr tesseract-ocr-tam`.

## API

| Method | Path | What |
|---|---|---|
| POST | `/messages` | `{text, sender}`: a chat message or transcript |
| POST | `/upload` | photo of a purchase order (multipart `file`) |
| POST | `/ask` | `{question}`: "what's pending for Ravi Tex?" |
| GET | `/orders`, `/flags`, `/messages` | data for the dashboard |
| POST | `/flags/{id}/resolve` | mark a flag as handled |

## Roadmap

| Phase | Goal | Done when |
|---|---|---|
| 1. Core (done) | Agent + tools + DB + API + dashboard + tests | 7 tests pass |
| 2. Real data | Collect 30–50 real (anonymised) order messages from 2–3 Tiruppur/Coimbatore businesses; build an eval set with expected orders | Eval script reports extraction accuracy |
| 3. Tamil + Tanglish | Prompt tuning and few-shot examples from the eval set; unit/size normalisation (dozen, "M-L-XL ratio 1:2:1") | ≥90% item/qty accuracy on eval set |
| 4. Handwriting | Plug in a fine-tuned Tamil TrOCR model behind `ocr.image_to_text`; fall back to Gemini vision | Photo POs parse end to end |
| 5. Channels | Telegram bot (free, quick), then WhatsApp Cloud API webhook; Whisper for voice notes | Send a voice note, see the order |
| 6. RAG | Index the business's price list, past orders and buyer terms; agent quotes prices and flags below-margin orders | Agent answers "price for 1000 polos?" from the price list |
| 7. Deploy | Docker → Google Cloud Run, Postgres on Cloud SQL or Neon, secrets in Secret Manager | Public demo URL |
| 8. Pilot | One real business uses it for 2 weeks; measure orders captured, errors caught, time saved | A short case study with numbers |

Phase 8 is the interview story: "a real shop used it, here's what it caught".
