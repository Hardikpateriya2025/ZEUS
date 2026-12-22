<div align="center">

# ⚡ ZEUS

### Your personal AI assistant. Local-first. Privacy-minded. Built to be yours.

**A JARVIS-inspired personal AI project powered by local models, memory, knowledge retrieval, and guarded agent workflows.**

<br />

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-Frontend-646CFF?style=for-the-badge&logo=vite&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black?style=for-the-badge)

<br />

**Private by design · Modular · Experimental · Open to improvement**

</div>

---

## ✨ What is ZEUS?

ZEUS is a personal AI assistant project inspired by the idea of JARVIS: an assistant that can understand requests, use relevant context, help manage information, and carry out carefully controlled tasks.

The current implementation runs its primary language model locally through **Ollama**. It combines a FastAPI backend with a React interface, SQLite-backed memory, document knowledge retrieval, agent planning, and local voice transcription.

ZEUS is designed to be a long-term, evolving personal assistant—not just a chat interface.

> **Project status:** Active development. Some capabilities are implemented, while others remain experimental or planned. Read the status and limitations below before relying on ZEUS for important tasks.

## 🎯 Project principles

| Principle | What it means |
|---|---|
| **Local-first** | The primary language model and personal memory run on the user's machine. |
| **Privacy-minded** | Local data stays under the user's control; secrets and local databases should not be committed. |
| **Honest operation** | ZEUS should not claim an action succeeded unless the result confirms it. |
| **Permission-aware** | Consequential actions should require clear approval and a supported tool. |
| **Evidence-aware** | Memory and document retrieval should not be treated as proof of claims they do not contain. |
| **Incremental development** | Features are tested and improved in small, verifiable steps. |

## 🚀 Current capabilities

### 🧠 Local AI chat
- Uses **Gemma 3 4B** through Ollama by default.
- Model selection can be configured with environment variables.
- Keeps the core inference path on the local machine.
- Maintains conversation context through the ZEUS backend.

### 🗃️ Memory and conversations
- SQLite-backed storage for conversations and saved memories.
- Create, retrieve, update, and delete memory records through the API.
- Semantic retrieval uses **`nomic-embed-text:latest`** by default.
- Conversation history and memory are managed separately.

### 📚 Personal knowledge base
- Upload and index supported documents.
- Current documented formats include PDF, TXT, and Markdown.
- Search indexed knowledge using semantic retrieval.
- Remove indexed documents through the API.
- When answering questions about uploaded material, ZEUS has a source-grounding path intended to rely on retrieved document content rather than inventing details.

### 🧭 Guarded agent workflows
The agent API provides planning and controlled execution around a small tool registry.

Current documented tools include:

- `get_datetime` — retrieve the server's date and time.
- `calculate` — perform basic arithmetic through a restricted evaluator.
- `search_knowledge` — search ZEUS memories and indexed document chunks.
- `create_note` — create a text note inside the designated `agent_workspace`.

Agent plans require explicit approval before execution. The current tool set is intentionally limited.

### 🎙️ Local voice transcription
- Voice transcription endpoint uses **MLX Whisper** on supported Apple Silicon systems.
- Browser speech synthesis is used by the frontend for spoken responses.
- Voice transcription is an optional local capability and may require additional setup.

### 🔎 Online lookup and source-aware answers
- The backend includes a search module using Wikipedia and DuckDuckGo lookup paths.
- A verification layer checks retrieved evidence and supports stricter abstention when evidence is insufficient.
- Online lookup requires an internet connection; it is not an offline capability.
- Search results and automated verification are not a guarantee of truth. Important claims should still be checked against authoritative sources.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    U[User] --> UI[React + Vite interface]
    UI --> API[FastAPI backend]
    API --> CHAT[Conversation orchestration]
    CHAT --> LLM[Ollama]
    LLM --> GEMMA[Gemma 3 4B]
    API --> MEM[SQLite memory and history]
    API --> KB[Document knowledge base]
    KB --> EMB[nomic-embed-text]
    API --> AG[Guarded agent planner]
    AG --> TOOLS[Restricted local tools]
    API --> VOICE[MLX Whisper transcription]
    CHAT --> SEARCH[Online lookup and verification]
    SEARCH --> WEB[Wikipedia / DuckDuckGo]
```

### Technology stack

| Layer | Technology | Responsibility |
|---|---|---|
| User interface | React 19 | Chat and assistant interface |
| Frontend tooling | Vite 8 | Local development and production builds |
| Backend | FastAPI | HTTP API and application orchestration |
| Main language model | Gemma 3 4B via Ollama | Local chat and reasoning |
| Embeddings | `nomic-embed-text:latest` via Ollama | Semantic retrieval |
| Persistence | SQLite | Conversations, memories, and knowledge metadata |
| Voice transcription | MLX Whisper | Local speech-to-text on supported Apple Silicon |
| Online lookup | Wikipedia and DuckDuckGo paths | External evidence retrieval |

---

## 🖥️ Requirements

The development environment currently targets:

- macOS on Apple Silicon for the MLX voice-transcription path.
- Python 3.12 recommended.
- Node.js and npm compatible with the installed Vite version.
- [Ollama](https://ollama.com/) installed and running.
- Sufficient memory and disk space for the local language and embedding models.

The default backend model configuration is:

| Purpose | Default model |
|---|---|
| Chat | `gemma3:4b` |
| Embeddings | `nomic-embed-text:latest` |

Pull the models through Ollama:

```bash
ollama pull gemma3:4b
ollama pull nomic-embed-text:latest
```

Check that Ollama is available:

```bash
ollama list
```

> Model downloads require an internet connection. Once downloaded, local inference does not require a paid model API.

## ⚙️ Setup

These instructions describe the development layout. Run commands from the repository root unless stated otherwise.

### 1. Clone the repository

```bash
git clone https://github.com/Hardikpateriya2025/ZEUS.git
cd ZEUS
```

### 2. Create a Python environment

Python 3.12 is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install backend dependencies

The repository's root currently does not include a pinned backend requirements file. Install the core runtime packages:

```bash
pip install fastapi uvicorn httpx pydantic python-multipart
```

Document parsing and optional voice features may require additional packages depending on the installed code path and platform. Do not assume the optional MLX voice stack is available on non-Apple-Silicon systems.

### 4. Install and start Ollama models

Install Ollama from [ollama.com](https://ollama.com/), start the Ollama service, and pull the models listed above.

### 5. Start the backend

From the repository root, with the Python environment activated:

```bash
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Backend health check:

```bash
curl http://127.0.0.1:8000/health
```

Additional runtime information:

```bash
curl http://127.0.0.1:8000/api/info
```

### 6. Start the frontend

Open a second terminal:

```bash
cd ZEUS/frontend
npm install
npm run dev
```

Open the local URL printed by Vite (typically `http://localhost:5173`).

Build the frontend:

```bash
npm run build
```

Run the frontend linter:

```bash
npm run lint
```

---

## 🔌 API overview

The backend exposes FastAPI routes. When the server is running, interactive API documentation is normally available at:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

### System and runtime

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Root endpoint |
| `GET` | `/health` | Health check |
| `GET` | `/api/status` | Runtime and Ollama status |
| `GET` | `/api/info` | ZEUS configuration and runtime information |

### Chat and conversations

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/chat` | Send a chat request |
| `GET` | `/api/conversations` | List conversations |
| `POST` | `/api/conversations` | Create a conversation |
| `DELETE` | `/api/conversations/{conversation_id}` | Delete a conversation |
| `GET` | `/api/history` | Retrieve chat history |
| `DELETE` | `/api/history` | Clear chat history |

### Memories and knowledge

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/memories` | List memories |
| `POST` | `/api/memories` | Create a memory |
| `PUT` | `/api/memories/{memory_id}` | Update a memory |
| `DELETE` | `/api/memories/{memory_id}` | Delete a memory |
| `GET` | `/api/knowledge` | List knowledge-base documents |
| `POST` | `/api/knowledge/upload` | Upload a document |
| `DELETE` | `/api/knowledge/{document_name}` | Remove a document |
| `POST` | `/api/knowledge/search` | Search indexed knowledge |

### Agent and voice

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/agent/tools` | List available agent tools |
| `POST` | `/api/agent/plan` | Create an agent plan |
| `POST` | `/api/agent/execute` | Execute an approved plan |
| `GET` | `/api/agent/activity` | Retrieve agent activity |
| `POST` | `/api/voice/transcribe` | Transcribe submitted audio |

For exact request and response schemas, use the live OpenAPI documentation at `/docs`. The route list is a high-level index, not a substitute for the API schemas.

---

## 🔐 Safety, privacy, and limitations

ZEUS is designed around controlled capabilities, but it is still a work in progress.

### Current safeguards
- Agent planning and execution are separated.
- Agent plans require explicit approval before execution.
- The calculator uses a restricted evaluator rather than arbitrary Python `eval`.
- Note creation is restricted to the `agent_workspace`.
- The documented agent tool registry does not provide unrestricted shell execution or arbitrary filesystem access.
- The assistant's system instructions emphasize truthful reporting and evidence-aware answers.

### Important limitations
- A local model can still produce incorrect or fabricated answers.
- Retrieval similarity does not prove that a claim is true.
- Automated source verification can miss errors or rely on weak sources.
- Online lookup requires internet access and external services may be unavailable.
- Voice transcription depends on optional platform-specific components.
- Do not use ZEUS as the sole authority for medical, legal, financial, security, or other high-stakes decisions.
- Do not provide passwords, API keys, authentication codes, or other secrets in ordinary notes or chat.

### Privacy notes
- The primary chat model and SQLite data are configured for local operation.
- Online lookup sends search queries to external services when used.
- Model downloads and package installation contact their respective providers.
- Review your local configuration and network activity before using ZEUS with sensitive information.

---

## 📁 Repository layout

```text
ZEUS/
├── app.py                         # FastAPI backend and orchestration
├── zeus_facts.py                  # Small verified fact table / checks
├── zeus_search.py                 # Online lookup helpers
├── zeus_verify.py                 # Source-aware verification logic
├── frontend/                      # React + Vite application
│   ├── src/
│   ├── package.json
│   └── vite.config.js
├── datasets/                      # Behaviour-training dataset versions
├── agent_workspace/               # Local note workspace (ignored by Git)
├── .gitignore
└── README.md
```

Local databases, virtual environments, model weights, backups, build outputs, and secrets should remain outside version control.

## 🧪 Development and testing

Before proposing a change:

1. Understand the current backend or frontend behavior.
2. Make a focused change.
3. Run the relevant backend checks and frontend build/lint.
4. Test the behavior through the local API or interface.
5. Confirm the observed result before describing the feature as complete.

Useful frontend checks:

```bash
cd frontend
npm run lint
npm run build
```

For backend route exploration, use `/docs` while the local API is running. Add automated backend tests as the project develops; do not treat a successful frontend build as proof that backend behavior is correct.

## 🗺️ Roadmap

The roadmap is directional, not a promise that every item is implemented.

- [x] Local LLM integration through Ollama
- [x] FastAPI backend and React interface
- [x] SQLite conversations and memory APIs
- [x] Semantic document knowledge retrieval
- [x] Guarded agent planning and limited local tools
- [x] Local voice transcription path for supported Apple Silicon systems
- [x] Online lookup and source-aware answer verification
- [ ] Improve factual reliability with stronger evidence evaluation
- [ ] Expand automated backend and end-to-end test coverage
- [ ] Improve tool-result handling, failure recovery, and action verification
- [ ] Improve multi-turn agent planning and permission handling
- [ ] Refine the voice interaction experience
- [ ] Evaluate behavior fine-tuning before considering any adapter for production

## 🤝 Contributing

ZEUS is developed incrementally. Contributions, bug reports, and thoughtful suggestions are welcome.

When proposing a change:

- Keep changes focused and explain the problem they solve.
- Preserve privacy and local-first defaults where possible.
- Never commit secrets, personal databases, model files, or virtual environments.
- Include reproducible steps and test results.
- Clearly distinguish implemented functionality from planned work.

## 📜 License

No license has been specified in this repository yet. Unless and until a license is added, standard copyright restrictions apply; do not assume the code is open for unrestricted reuse.

## 👤 Project

Created and maintained by **Hardik Pateriya**.

- GitHub: [Hardikpateriya2025](https://github.com/Hardikpateriya2025)
- Repository: [ZEUS](https://github.com/Hardikpateriya2025/ZEUS)

---

<div align="center">

**ZEUS — A smarter assistant, built one verified step at a time.**

<sub>Local-first ambition. Evidence-aware answers. Permission before action.</sub>

</div>
