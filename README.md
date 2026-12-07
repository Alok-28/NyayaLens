# NyayaLens

**Both sides of a case, under India's new criminal laws.**

On 1 July 2024 the Bharatiya Nyaya Sanhita (BNS) replaced the Indian Penal Code and renumbered almost every offence: IPC 420 is now BNS 318(4), IPC 302 is BNS 103(1), and IPC 304A became BNS 106(1) with a higher maximum sentence. NyayaLens takes a plain-language account of an incident and finds the BNS sections that apply, along with their old IPC numbers and verified punishment and bail details. It then drafts the prosecution's and the defense's arguments from those sections only, and asks for the facts it is missing.

<p align="center">
  <img src="docs/screenshots/01-home.jpg" alt="NyayaLens input screen: a hit-and-run narrative with live-detected sections BNS 125 (was IPC 336, 337, 338), BNS 281 (was IPC 279) and MVA 134, plus an incident-date field" width="100%">
</p>

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/02-results-bns.jpg" alt="Analysis of an incident after July 2024: BNS sections with their IPC predecessors, punishment, bail and arrest details"></td>
    <td width="50%"><img src="docs/screenshots/04-results-ipc.jpg" alt="Analysis of a 2023 incident: an IPC-applies banner and sections labelled 'applies as IPC 406'"></td>
  </tr>
  <tr>
    <td align="center"><sub>2025 incident: the BNS applies. The model's "IPC 338" was corrected to BNS 125.</sub></td>
    <td align="center"><sub>2023 incident: the IPC still applies (BNS s.358), so the analysis says so.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/05-convert.jpg" alt="IPC to BNS converter showing IPC 304A to BNS 106(1) with what changed"></td>
    <td width="50%"><img src="docs/screenshots/06-convert-dark-mobile.jpg" alt="Converter in dark mode on a phone, searching for cheating"></td>
  </tr>
  <tr>
    <td align="center"><sub>The IPC → BNS converter</sub></td>
    <td align="center"><sub>Dark mode, mobile</sub></td>
  </tr>
</table>

<sub>Screenshots are from a local run with a stubbed LLM and keyword retrieval (no Pinecone).</sub>

---

## What it does

- **Works in BNS, speaks IPC.** Every section in the dataset records the IPC section it replaced and what changed. Badges, results and the converter all show both numbers, for example "BNS 281 · was IPC 279".
- **Picks the right code from the incident date.** Offences committed before 1 July 2024 are still tried under the IPC (BNS section 358). Give an incident date and the analysis switches to "IPC applies" and frames each section as, for example, "applies as IPC 406".
- **Translates old numbers in your text.** If a narrative or an FIR mentions "IPC 420" or "section 406 IPC", NyayaLens shows the BNS equivalent live and always retrieves that section. IPC sections with no BNS equivalent are flagged, for example IPC 377 or IPC 497 (adultery, struck down in 2018).
- **Refuses to invent law, and corrects slips.** The model may cite only the retrieved sections. A citation in old numbering ("IPC 338") or a loose form ("Section 125(b) BNS") is matched to the retrieved section and corrected. Anything else is removed, and each removal lowers confidence by 0.1.
- **Takes punishment and bail from data, not the model.** Each cited section carries its maximum punishment and whether it is bailable and cognizable, all from the bundled dataset.
- **Knows what isn't law yet.** BNS 106(2), the 10-year hit-and-run clause, was never brought into force. It is marked as such, deprioritised, and the model is told not to apply it.
- **IPC → BNS converter.** A searchable table of about 100 sections at `/convert`, with notes on what changed and the punishment for every section the analyzer can cite.
- **Asks for missing facts.** The model's `missing_info` becomes follow-up questions. The answers are added to the narrative and the case is analyzed again.
- **Rate limited.** Analyses are capped per client per hour (`RATE_LIMIT_PER_HOUR`). Counts are kept in Redis when it is available and in memory otherwise. Clients are identified by a hash of their IP address, which the Next.js proxy passes on with a shared secret (`PROXY_SECRET`).
- **Degrades instead of failing.** Redis, Pinecone and PostgreSQL are all optional.

## How it works

```mermaid
flowchart TD
    A["Narrative + location + incident date<br/>(Next.js form)"] --> B["POST /analyze-case"]
    B --> RL{"Rate limit<br/>per client / hour"}
    RL -- over --> X["429 + Retry-After"]
    RL --> C{"Redis cache hit?<br/>text + location + date"}
    C -- yes --> R
    C -- no --> D["Detection<br/>whole-word keywords from laws.json<br/>IPC 420 → BNS 318(4)"]
    D --> E["Hybrid retrieval<br/>Pinecone top-5 (Pinecone Inference embeddings)<br/>+ up to 3 keyword-only matches<br/>+ explicitly named sections"]
    E -. "timeout 5 s or unavailable" .-> F["Keyword retrieval<br/>scored by hits, death-only sections gated"]
    E --> P
    F --> P["Prompt: each section with IPC predecessor,<br/>change note, in-force status, applicable code"]
    P --> G["Groq: primary → fallback model, JSON only"]
    G --> H["Hallucination guard<br/>normalise + correct IPC citations,<br/>drop the rest, attach dataset facts"]
    H --> R["Analysis"] --> UI["Results page"]
    UI -- "answers to missing_info" --> RF["POST /cases/{id}/refine"] --> D
```

| Piece | Where |
| --- | --- |
| Law dataset (43 sections: BNS, IT Act, MV Act, DV Act) | [`packages/legal-data/laws.json`](packages/legal-data/laws.json) |
| IPC ↔ BNS correspondence table (about 100 rows) | [`packages/legal-data/ipc_bns_map.json`](packages/legal-data/ipc_bns_map.json) |
| Catalog, citation parser, conversions | [`apps/api/services/law_catalog.py`](apps/api/services/law_catalog.py) |
| Detection and live badges | [`apps/api/services/jurisdiction.py`](apps/api/services/jurisdiction.py) |
| Retrieval (hybrid Pinecone + keywords, keyword fallback) | [`retrieval.py`](apps/api/services/retrieval.py), [`fallback_store.py`](apps/api/services/fallback_store.py) |
| Prompts and applicable-code logic | [`apps/api/services/prompts.py`](apps/api/services/prompts.py) |
| Hallucination guard and citation correction | [`apps/api/services/validation.py`](apps/api/services/validation.py) |
| Rate limiter | [`apps/api/services/rate_limit.py`](apps/api/services/rate_limit.py) |
| Converter and dataset endpoints | [`apps/api/routers/lookup.py`](apps/api/routers/lookup.py) |

## Tech stack

| Layer | Technology |
| --- | --- |
| Frontend | Next.js 14 (App Router), React 18, TypeScript, CSS Modules, Geist |
| API | FastAPI, Pydantic v2, Server-Sent Events |
| LLM | Groq, JSON mode, primary and fallback models |
| Retrieval | Hybrid: Pinecone vector search (embeddings by Pinecone Inference, `llama-text-embed-v2`) merged with whole-word keyword matching; keywords alone as fallback |
| Storage / cache (optional) | PostgreSQL (SQLAlchemy async, Alembic), Redis |

## Getting started

Prerequisites: Python 3.11+, Node.js 18+, a [Groq API key](https://console.groq.com/keys). Pinecone, PostgreSQL and Redis are optional.

```bash
cp .env.example .env          # add GROQ_API_KEY
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
uvicorn apps.api.main:app --reload --port 8000
```

```bash
cd apps/web && npm install && npm run dev
```

Open <http://localhost:3000>. Click **Hit and run**, **Online fraud** or **Old IPC case** to load an example. The converter is at <http://localhost:3000/convert>.

| Variable | Default | Notes |
| --- | --- | --- |
| `GROQ_API_KEY` | | Required. |
| `GROQ_MODEL_PRIMARY` / `GROQ_MODEL_FALLBACK` | `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | When both hit Groq's usage limits, the API answers 503 with `Retry-After`. |
| `GROQ_REASONING_EFFORT` | `low` | For gpt-oss models. Less thinking: faster answers and about 2 analyses a minute on Groq's free tier (8K tokens/min). Empty to disable. |
| `GROQ_MAX_TOKENS` | `2048` | Groq counts prompt + this against the per-minute limit; an analysis uses about 1K. |
| `PINECONE_API_KEY` | | Optional. Enables hybrid retrieval (vectors + keywords). Empty means keywords only. |
| `PINECONE_INDEX` | `nyayalens-legal` | Serverless, cosine; the dimension follows the model (1024). |
| `PINECONE_EMBED_MODEL` | `llama-text-embed-v2` | Pinecone-hosted embedding model. No model runs on the API server. |
| `DATABASE_URL` | | Optional. Empty or unreachable means cases are kept in memory (the latest 500). Neon/Supabase URLs with `sslmode=require` work as given. |
| `REDIS_URL` | `redis://localhost:6379/0` | Caching and shared rate-limit counts. |
| `RATE_LIMIT_PER_HOUR` | `10` | Analyses plus refinements per client per hour. `0` disables. |
| `CORS_ORIGINS` | `http://localhost:3000` | |
| `PROXY_SECRET` | | Set the same random value on the API and the web app, so rate limits apply per visitor. |
| `WEB_CONCURRENCY` | `1` | Docker image only: gunicorn workers. Raise it only with a database, since in-memory cases are per worker. |

To build the Pinecone index from the bundled dataset, run `python packages/legal-data/embed_laws.py` once (it creates the index if needed; run it again after editing `laws.json`). The `docker compose up --build` command runs everything.

## Tests and checks

```bash
pytest                                   # 54 tests, no keys or services needed
ruff check . && ruff format --check .
mypy .
cd apps/web && npx tsc --noEmit && npm run lint && npm run build
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/analyze-case` | Body: `case_text`, `location`, optional `incident_date` (YYYY-MM-DD), `stream`. |
| `POST` | `/detect-jurisdiction` | Live badges plus IPC → BNS notes for `{ "text": "..." }`. |
| `POST` | `/cases/{id}/refine` | Adds follow-up answers and re-runs the analysis. |
| `GET` | `/cases/{id}`, `/cases` | Stored cases. `jurisdiction.code` is `BNS` or `IPC`. |
| `GET` | `/convert?section=420&from=ipc` | IPC → BNS (or `from=bns`, or `auto`). |
| `GET` | `/law-map` | Full IPC ↔ BNS table. |
| `GET` | `/laws`, `/laws/{section}` | The citable dataset, for example `/laws/BNS 318(4)`. |
| `GET` | `/health` · `POST /feedback` | Service status, analysis feedback. |

## About the law data

Section texts in `laws.json` follow the bare acts, condensed in places. Punishments were checked against the BNS bare act and published IPC-to-BNS tables (December 2026). Motor Vehicles Act penalties reflect the 2019 amendment. The dataset covers common offences, not the whole code. Check anything you rely on against [India Code](https://www.indiacode.nic.in).

## Limitations

- 43 citable sections. The converter covers about 100 common IPC sections, not all 511.
- The BNSS (procedure) and the BSA (evidence) are not modelled yet.
- Keyword retrieval is English-only.

## Disclaimer

NyayaLens is an educational project. Its output is AI-generated and is **not legal advice**. Consult a qualified lawyer about a real legal matter.

## Credits and license

NyayaLens began as a fork of [AndhaKaanun](https://github.com/ayushcody/andhakaanun) by Ayush Chougula, which provided the FastAPI and Next.js pipeline, the prosecution and defense prompt design, and the refinement loop. NyayaLens adds the BNS migration, the IPC ↔ BNS layer and converter, incident-date code selection, citation correction, dataset-backed punishment and bail details, whole-word and death-gated retrieval, rate limiting, and the redesign. See [CHANGES.md](CHANGES.md).

Released under the [MIT License](LICENSE).
