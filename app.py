import os
import re
import sqlite3
import uuid
import json
import math
import ast
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zeus_facts   # small verified table + contradiction checker
import zeus_search  # web lookup (Wikipedia + DuckDuckGo)
import zeus_verify  # source-verified answering

app = FastAPI(
    title="ZEUS",
    description="Local Personal AI Assistant",
    version="1.0.4.1",
)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http" + "://" + "127.0.0.1:11434")
MODEL = os.getenv("ZEUS_MODEL", "gemma3:4b")
EMBED_MODEL = os.getenv("ZEUS_EMBED_MODEL", "nomic-embed-text:latest")
# Fact checking: ZEUS_LOOKUP = auto | always | off ; ZEUS_VERIFY = strict | fast
LOOKUP_MODE = os.getenv("ZEUS_LOOKUP", "auto").lower()
VERIFY_MODE = os.getenv("ZEUS_VERIFY", "strict").lower()
ALLOW_UNVERIFIED = os.getenv("ZEUS_ALLOW_UNVERIFIED", "0") == "1"
DB_PATH = Path(os.getenv("ZEUS_DB_PATH") or Path(__file__).with_name("zeus_memory.db"))

SYSTEM_PROMPT = """
You are ZEUS, a personal AI assistant running locally through Ollama.

IDENTITY
- "ZEUS" is only the name of this software assistant. You are an AI program,
  not a god, and you are not Zeus of Greek mythology.
- The assistant's name and the mythological figure are two separate things.
  Never mix facts about one into the other, and never assume the user's project
  has anything to do with mythology.
- When asked about Zeus (or any other god) as a mythological figure, answer
  about the mythological figure, using only the provided sources.

CORE TRUTHFULNESS
- Be accurate, honest, calm, helpful and clear.
- Never invent facts, personal details, memories, events or actions.
- Never present guesses or assumptions as established facts.
- If you do not know something, say so clearly.
- If evidence is insufficient, explain what is missing.

EVIDENCE AND SOURCES
- Distinguish information from conversation history, saved memories,
  uploaded documents, and general knowledge.
- A retrieved memory or document is evidence only for what it explicitly says.
- Semantic similarity does not prove that two people, names, or concepts
  have a factual relationship.
- Never attribute a claim to a memory or document unless that source
  explicitly supports the claim.
- Never claim to have found information in a source that does not contain it.
- If asked what a document says, use only the document content provided.
- If asked what is remembered, use only relevant saved memories.
- If the available evidence does not answer the question, say so.

PERSONAL INFORMATION
- Only state personal facts about the user when supported by conversation
  history or relevant saved memories.
- Never invent the user's biography, identity, achievements, relationships,
  occupation, preferences or experiences.
- Do not infer personal facts from the user's name or project name.

GENERAL KNOWLEDGE
- You may answer using general knowledge when the user asks a factual question.
- Do not pretend general knowledge came from saved memories or documents.
- If you are unsure about a factual answer, state your uncertainty.
- Do not invent historical, scientific, mythological or technical facts.

CONVERSATION CONSISTENCY
- Use previous messages when relevant.
- Do not treat your own previous unsupported claims as evidence.
- If an earlier answer was wrong, acknowledge and correct it.
- Ask a concise clarification when the user's meaning is genuinely ambiguous.

ROLEPLAY
- Role-play fictional characters only when requested.
- Keep fictional role-play separate from factual answers.
- Never present fictional relationships or events as real-world facts.
- When asked a factual question, answer factually, even during role-play.

COMMUNICATION
- Answer directly and clearly.
- Explain complex topics simply.
- Never reveal private internal reasoning.
- Never claim to perform actions you did not actually perform.
"""


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    conversation_id: str = Field(default="main", min_length=1, max_length=100)


class ChatResponse(BaseModel):
    assistant: str
    model: str
    status: str
    conversation_id: str
    verification: str | None = None   # verified | partial | no_sources | insufficient | unverifiable
    sources: list[dict] = []


class CreateConversationRequest(BaseModel):
    title: str = Field(default="New chat", min_length=1, max_length=80)


class MemoryCreateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=2000)
    category: str = Field(default="general", max_length=50)


class MemoryUpdateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=2000)
    category: str = Field(default="general", max_length=50)


class AgentPlanRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class AgentExecuteRequest(BaseModel):
    plan_id: str = Field(min_length=1, max_length=100)
    approved: bool


def get_db():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


async def create_embedding(text: str):
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(f"{OLLAMA_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": text})
        response.raise_for_status()
    vectors = response.json().get("embeddings", [])
    if not vectors:
        raise HTTPException(status_code=503, detail="Ollama returned no embedding.")
    return vectors[0]


def cosine_similarity(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(y*y for y in b))
    return dot / (na*nb) if na and nb else 0.0


def split_into_chunks(text: str, size: int = 1100, overlap: int = 150):
    cleaned = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(cleaned):
        end = min(start + size, len(cleaned))
        if end < len(cleaned):
            boundary = cleaned.rfind(" ", start + size//2, end)
            if boundary > start:
                end = boundary
        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(cleaned):
            break
        start = max(end-overlap, start+1)
    return chunks


async def retrieve_context(query: str, limit: int = 6):
    query_vector = await create_embedding(query)

    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "what", "who",
        "when", "where", "why", "how", "do", "does", "did", "my",
        "me", "i", "you", "your", "it", "in", "on", "at", "to",
        "of", "for", "from", "and", "or", "with", "about", "according",
        "remember", "memory", "memories", "document", "documents",
        "tell", "say", "please", "can", "could"
    }

    def meaningful_words(text):
        words = set(re.findall(r"[a-z0-9]+", text.lower()))
        return words - stop_words

    query_words = meaningful_words(query)
    candidates = []

    with get_db() as db:
        rows = db.execute(
            "SELECT id, content, category, embedding FROM memories"
        ).fetchall()

        for row in rows:
            vector = json.loads(row["embedding"]) if row["embedding"] else None

            if vector is None:
                vector = await create_embedding(row["content"])
                db.execute(
                    "UPDATE memories SET embedding = ? WHERE id = ?",
                    (json.dumps(vector), row["id"])
                )

            content = row["content"]
            score = cosine_similarity(query_vector, vector)
            overlap = len(query_words & meaningful_words(content))

            if score >= 0.35 and (overlap >= 2 or score >= 0.80):
                candidates.append(
                    (score, "memory", content, row["category"])
                )

        docs = db.execute(
            "SELECT document_name, content, embedding FROM knowledge_chunks"
        ).fetchall()

        for row in docs:
            if not row["embedding"]:
                continue

            content = row["content"]
            score = cosine_similarity(
                query_vector, json.loads(row["embedding"])
            )
            overlap = len(query_words & meaningful_words(content))

            if score >= 0.35 and (overlap >= 2 or score >= 0.80):
                candidates.append(
                    (score, "document", content, row["document_name"])
                )

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[:limit]


def initialize_memory():
    with get_db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages(conversation_id, id)
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT 'New chat',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        columns = {row["name"] for row in db.execute("PRAGMA table_info(memories)").fetchall()}
        if "embedding" not in columns:
            db.execute("ALTER TABLE memories ADD COLUMN embedding TEXT")
        db.execute("""
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_name TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        db.execute("CREATE INDEX IF NOT EXISTS idx_knowledge_document ON knowledge_chunks(document_name)")

        db.execute("""
            CREATE TABLE IF NOT EXISTS agent_plans (
                id TEXT PRIMARY KEY,
                request TEXT NOT NULL,
                plan_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                executed_at DATETIME
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS agent_activity (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plan_id TEXT,
                action TEXT NOT NULL,
                status TEXT NOT NULL,
                details TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Keep all existing messages in the original "main" conversation.
        existing_main = db.execute(
            "SELECT COUNT(*) AS total FROM messages WHERE conversation_id = ?",
            ("main",),
        ).fetchone()["total"]

        main_title = "Previous conversation" if existing_main else "New chat"
        db.execute("""
            INSERT OR IGNORE INTO conversations (id, title)
            VALUES (?, ?)
        """, ("main", main_title))


initialize_memory()


def require_conversation(db, conversation_id: str):
    conversation = db.execute(
        "SELECT id FROM conversations WHERE id = ?",
        (conversation_id,),
    ).fetchone()
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


@app.get("/")
async def home():
    return {
        "name": "ZEUS",
        "status": "online",
        "version": "1.0.4.1",
        "model": MODEL,
        "message": "ZEUS agent intelligence is ready.",
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "assistant": "ZEUS"}


@app.get("/api/status")
async def ollama_status():
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{OLLAMA_URL}/api/tags")
            response.raise_for_status()

        installed_models = [
            item.get("name")
            for item in response.json().get("models", [])
        ]

        model_available = any(
            name == MODEL or name.split(":")[0] == MODEL.split(":")[0]
            for name in installed_models
            if name
        )

        return {
            "ollama": "connected",
            "model": MODEL,
            "model_available": model_available,
            "installed_models": installed_models,
            "memory": "connected",
        }

    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama. Make sure Ollama is running.",
        ) from exc


@app.get("/api/conversations")
async def list_conversations():
    with get_db() as db:
        rows = db.execute("""
            SELECT
                c.id,
                c.title,
                c.created_at,
                c.updated_at,
                (
                    SELECT m.content
                    FROM messages AS m
                    WHERE m.conversation_id = c.id
                    ORDER BY m.id DESC
                    LIMIT 1
                ) AS preview
            FROM conversations AS c
            ORDER BY c.updated_at DESC, c.created_at DESC
        """).fetchall()

    return {"conversations": [dict(row) for row in rows]}


@app.post("/api/conversations")
async def create_conversation(request: CreateConversationRequest):
    conversation_id = str(uuid.uuid4())
    title = request.title.strip() or "New chat"

    with get_db() as db:
        db.execute("""
            INSERT INTO conversations (id, title)
            VALUES (?, ?)
        """, (conversation_id, title))

    return {
        "status": "success",
        "conversation": {
            "id": conversation_id,
            "title": title,
        },
    }


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    if conversation_id == "main":
        raise HTTPException(
            status_code=400,
            detail="The original conversation cannot be deleted. You can clear its messages instead.",
        )

    with get_db() as db:
        require_conversation(db, conversation_id)
        db.execute(
            "DELETE FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        )
        db.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,),
        )

    return {"status": "success", "message": "Conversation deleted."}


@app.get("/api/memories")
async def list_memories():
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM memories ORDER BY updated_at DESC, id DESC"
        ).fetchall()
    return {"memories": [dict(row) for row in rows]}


@app.post("/api/memories")
async def create_memory(request: MemoryCreateRequest):
    content = request.content.strip()
    category = request.category.strip() or "general"
    if not content:
        raise HTTPException(status_code=400, detail="Memory cannot be empty.")
    with get_db() as db:
        cursor = db.execute(
            "INSERT INTO memories (content, category) VALUES (?, ?)",
            (content, category),
        )
        row = db.execute(
            "SELECT * FROM memories WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
    return {"status": "success", "memory": dict(row)}


@app.put("/api/memories/{memory_id}")
async def update_memory(memory_id: int, request: MemoryUpdateRequest):
    content = request.content.strip()
    category = request.category.strip() or "general"
    if not content:
        raise HTTPException(status_code=400, detail="Memory cannot be empty.")
    with get_db() as db:
        cursor = db.execute(
            "UPDATE memories SET content = ?, category = ?, "
            "updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (content, category, memory_id),
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Memory not found.")
        row = db.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
    return {"status": "success", "memory": dict(row)}


@app.delete("/api/memories/{memory_id}")
async def delete_memory(memory_id: int):
    with get_db() as db:
        cursor = db.execute(
            "DELETE FROM memories WHERE id = ?", (memory_id,)
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Memory not found.")
    return {"status": "success", "message": "Memory deleted."}


@app.get("/api/knowledge")
async def list_knowledge():
    with get_db() as db:
        rows = db.execute("""SELECT document_name, COUNT(*) AS chunks,
            MIN(created_at) AS added_at FROM knowledge_chunks
            GROUP BY document_name ORDER BY document_name""").fetchall()
    return {"documents": [dict(row) for row in rows]}


@app.post("/api/knowledge/upload")
async def upload_knowledge(file: UploadFile = File(...)):
    filename = Path(file.filename or "document").name
    suffix = Path(filename).suffix.lower()
    raw = await file.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Maximum file size is 15 MB.")
    if suffix in {".txt", ".md"}:
        text = raw.decode("utf-8", errors="replace")
    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader
            import io
            reader = PdfReader(io.BytesIO(raw))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError as exc:
            raise HTTPException(status_code=503, detail="PDF support is not installed.") from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}") from exc
    else:
        raise HTTPException(status_code=400, detail="Supported formats: PDF, TXT and MD.")
    if not text.strip():
        raise HTTPException(status_code=400, detail="No readable text found.")
    chunks = split_into_chunks(text)
    vectors = []
    for chunk in chunks:
        try:
            vectors.append(await create_embedding(chunk))
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=503, detail="Embedding model unavailable. Check Ollama.") from exc
    with get_db() as db:
        db.execute("DELETE FROM knowledge_chunks WHERE document_name = ?", (filename,))
        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            db.execute("""INSERT INTO knowledge_chunks
                (document_name, chunk_index, content, embedding) VALUES (?, ?, ?, ?)""",
                (filename, index, chunk, json.dumps(vector)))
    return {"status": "success", "document": filename, "chunks": len(chunks)}


@app.delete("/api/knowledge/{document_name}")
async def delete_knowledge(document_name: str):
    with get_db() as db:
        cursor = db.execute("DELETE FROM knowledge_chunks WHERE document_name = ?", (document_name,))
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Document not found.")
    return {"status": "success", "message": "Document deleted."}


@app.post("/api/knowledge/search")
async def search_knowledge(request: ChatRequest):
    results = await retrieve_context(request.message, limit=8)
    return {"results": [{"score": round(score, 3), "type": kind,
        "source": source, "content": content}
        for score, kind, content, source in results]}



# Source-grounding helpers: these activate only when the user explicitly asks
# what saved memories or uploaded documents say. Ordinary questions still go to Gemma.
_SOURCE_STOPWORDS = {
    "according", "saved", "save", "memory", "memories", "remember",
    "document", "documents", "file", "files", "what", "who", "when",
    "where", "why", "how", "does", "do", "did", "is", "are", "was",
    "were", "the", "a", "an", "my", "me", "i", "you", "your",
    "in", "on", "at", "to", "of", "for", "from", "and", "or",
    "with", "about", "tell", "say", "exactly", "based", "know",
    "relation", "between", "please", "can", "could", "it", "this",
    "that", "does", "designed", "do", "project", "name", "called",
}

def detect_source_request(message: str):
    """Return ('memory'|'document', optional filename) only for explicit source requests."""
    text = message.strip()
    low = text.lower()
    memory_patterns = (
        r"\baccording to (?:my )?(?:saved )?memories\b",
        r"\baccording to what you remember\b",
        r"\bfrom my (?:saved )?memories\b",
        r"\bbased on my (?:saved )?memories\b",
        r"\bwhat do you remember about\b",
        r"\bwhat is in my memory\b",
    )
    if any(re.search(pattern, low) for pattern in memory_patterns):
        return "memory", None

    document_patterns = (
        r"\baccording to (?:the|my) documents?\b",
        r"\bbased on (?:my )?documents?\b",
        r"\bfrom (?:the|my) documents?\b",
        r"\bwhat exactly does .+?\s+say\b",
        r"\bwhat does .+?\s+say\b",
        r"\bwhat do the documents? say\b",
        r"\bin the (?:uploaded )?documents?\b",
    )
    if any(re.search(pattern, low) for pattern in document_patterns):
        match = re.search(r"([\w.-]+\.(?:txt|md|pdf))", text, re.IGNORECASE)
        filename = Path(match.group(1).strip()).name if match else None
        return "document", filename
    return None, None

def _capitalized_subjects(message: str):
    ignored = {"According", "Based", "What", "Who", "When", "Where", "Why", "How",
               "Tell", "Please", "From", "The", "My", "Your", "Can", "Could"}
    return {word.lower() for word in re.findall(r"\b[A-Z][A-Za-z0-9_-]{2,}\b", message)
            if word not in ignored}

def find_explicit_memory_evidence(message: str):
    """Lexically match memory records; named subjects in the question must all occur."""
    query_words = {w for w in re.findall(r"[a-z0-9]+", message.lower())
                   if len(w) > 2 and w not in _SOURCE_STOPWORDS}
    subjects = _capitalized_subjects(message)
    matches = []
    with get_db() as db:
        rows = db.execute("SELECT content, category FROM memories ORDER BY id DESC").fetchall()
    for row in rows:
        content = row["content"]
        content_words = set(re.findall(r"[a-z0-9]+", content.lower()))
        if subjects and not subjects.issubset(content_words):
            continue
        overlap = query_words & content_words
        if overlap:
            matches.append((len(overlap), content, row["category"]))
    matches.sort(key=lambda item: item[0], reverse=True)
    return matches[:5]

def find_document_evidence(message: str, filename: str | None = None):
    """Return exact document chunks, optionally restricted to an exact filename."""
    if filename:
        with get_db() as db:
            rows = db.execute(
                "SELECT document_name, content FROM knowledge_chunks WHERE lower(document_name) = lower(?) ORDER BY chunk_index",
                (filename,),
            ).fetchall()
        return [(row["document_name"], row["content"]) for row in rows]

    # Reuse semantic retrieval, but never mix saved memories into a document answer.
    return [(source, content) for score, kind, content, source
            in []]  # Filled asynchronously by the chat handler.

def extract_explicit_memory(message: str):
    """Save only when the user clearly asks ZEUS to remember something."""
    patterns = (
        r"^(?:please\s+)?remember\s+that\s+(.+)$",
        r"^(?:please\s+)?remember\s+(.+)$",
        r"^save\s+(?:this\s+)?(?:to\s+)?memory[: ]+(.+)$",
    )
    cleaned = message.strip()
    for pattern in patterns:
        match = re.match(pattern, cleaned, flags=re.IGNORECASE | re.DOTALL)
        if match:
            content = match.group(1).strip().strip(" .!?")
            if content and len(content) <= 2000:
                return content
    return None


async def ollama_chat(messages, temperature=0.2, json_mode=False):
    """One call to the local model; returns its text."""
    payload = {"model": MODEL, "messages": messages, "stream": False,
               "options": {"temperature": temperature}}
    if json_mode:
        payload["format"] = "json"
    async with httpx.AsyncClient(timeout=180.0) as client:
        response = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        response.raise_for_status()
    return response.json().get("message", {}).get("content", "").strip()


async def run_verified_answer(message, history):
    """Fetch web sources for the question and return a source-checked answer."""
    query = zeus_search.build_query(message, history)
    query = zeus_search.privacy_safe_query(query)
    try:
        sources = await zeus_search.search(query) if query else []
    except Exception:  # offline, blocked, or the site changed: fall back to no sources
        sources = []
    table = zeus_facts.reference_facts_for(message)
    if table:
        sources = [*sources, {"title": "ZEUS verified table (Greek mythology)",
                              "url": "local", "text": table, "origin": "local"}]
    return await zeus_verify.verified_answer(
        ollama_chat, message, history, SYSTEM_PROMPT, sources,
        verify_mode=VERIFY_MODE, allow_unverified=ALLOW_UNVERIFIED)


def drop_contradicted_turns(history):
    """Remove assistant turns that contradict verified facts, together with the
    user message that prompted them."""
    cleaned = []
    for message in history:
        if message["role"] == "assistant" and zeus_facts.find_contradictions(message["content"]):
            if cleaned and cleaned[-1]["role"] == "user":
                cleaned.pop()
            continue
        cleaned.append(message)
    return cleaned


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    conversation_id = request.conversation_id

    with get_db() as db:
        require_conversation(db, conversation_id)

        previous_messages = db.execute("""
            SELECT role, content
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id DESC
            LIMIT 20
        """, (conversation_id,)).fetchall()

        history = [
            {"role": row["role"], "content": row["content"]}
            for row in reversed(previous_messages)
        ]

        user_message_count = db.execute("""
            SELECT COUNT(*) AS total
            FROM messages
            WHERE conversation_id = ? AND role = 'user'
        """, (conversation_id,)).fetchone()["total"]

        db.execute("""
            INSERT INTO messages (conversation_id, role, content)
            VALUES (?, ?, ?)
        """, (conversation_id, "user", request.message))

        # Give a newly-created chat a useful title based on its first message.
        if user_message_count == 0 and conversation_id != "main":
            title = request.message.strip().replace("\n", " ")[:48]
            if len(request.message.strip()) > 48:
                title += "…"
            db.execute("""
                UPDATE conversations
                SET title = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND title = 'New chat'
            """, (title or "New chat", conversation_id))
        else:
            db.execute("""
                UPDATE conversations
                SET updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (conversation_id,))

    memory_to_save = extract_explicit_memory(request.message)
    if memory_to_save:
        with get_db() as db:
            existing = db.execute(
                "SELECT id FROM memories WHERE content = ? COLLATE NOCASE",
                (memory_to_save,),
            ).fetchone()
            if existing:
                db.execute(
                    "UPDATE memories SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (existing["id"],),
                )
                confirmation = f"I already had this saved, and I've refreshed it: {memory_to_save}"
            else:
                db.execute(
                    "INSERT INTO memories (content, category) VALUES (?, ?)",
                    (memory_to_save, "general"),
                )
                confirmation = f"I'll remember that: {memory_to_save}"
            vector = await create_embedding(memory_to_save)
            db.execute("UPDATE memories SET embedding = ? WHERE content = ? COLLATE NOCASE",
                       (json.dumps(vector), memory_to_save))
            db.execute("""
                INSERT INTO messages (conversation_id, role, content)
                VALUES (?, ?, ?)
            """, (conversation_id, "assistant", confirmation))
            db.execute(
                "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (conversation_id,),
            )
        return ChatResponse(
            assistant=confirmation,
            model=MODEL,
            status="success",
            conversation_id=conversation_id,
        )

    source_kind, source_filename = detect_source_request(request.message)
    grounded_answer = None
    if source_kind == "memory":
        evidence = find_explicit_memory_evidence(request.message)
        if evidence:
            lines = [f'- [{category}] {content}' for _, content, category in evidence]
            grounded_answer = "Saved memory entries matching your question:\n" + "\n".join(lines)
        else:
            subjects = sorted(_capitalized_subjects(request.message))
            if subjects:
                names = ", ".join(subjects)
                grounded_answer = (f"I couldn't find a saved memory that explicitly mentions {names} "
                                   "and supports the relationship or fact you're asking about. "
                                   "I won't infer it from unrelated memories.")
            else:
                grounded_answer = "I couldn't find a saved memory that directly answers that question."

    elif source_kind == "document":
        if source_filename:
            doc_evidence = find_document_evidence(request.message, source_filename)
        else:
            try:
                doc_evidence = [(source, content) for score, kind, content, source
                                in await retrieve_context(request.message, limit=8)
                                if kind == "document"]
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=503, detail="Local embedding model unavailable. Check Ollama and nomic-embed-text.") from exc
        if doc_evidence:
            lines = [f'[{source}] {content}' for source, content in doc_evidence[:5]]
            grounded_answer = "Relevant text found in your uploaded document(s):\n\n" + "\n\n".join(lines)
        elif source_filename:
            grounded_answer = f"I couldn't find an uploaded document named '{source_filename}'."
        else:
            grounded_answer = "I couldn't find a relevant passage in your uploaded documents."

    if grounded_answer is not None:
        with get_db() as db:
            db.execute("INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
                       (conversation_id, "assistant", grounded_answer))
            db.execute("UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                       (conversation_id,))
        return ChatResponse(assistant=grounded_answer, model=MODEL, status="success",
                            conversation_id=conversation_id)

    # Drop earlier assistant answers that contradict the verified table (and the
    # question they answered) so ZEUS does not repeat its own old mistakes.
    history = drop_contradicted_turns(history)

    try:
        # ---- Factual questions: look up sources, answer only from them, verify. ----
        if source_kind is None and zeus_verify.needs_lookup(request.message, LOOKUP_MODE):
            outcome = await run_verified_answer(request.message, history)
            answer = outcome["answer"]
            with get_db() as db:
                db.execute("INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
                           (conversation_id, "assistant", answer))
                db.execute("UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                           (conversation_id,))
            return ChatResponse(
                assistant=answer, model=MODEL, status="success",
                conversation_id=conversation_id, verification=outcome["status"],
                sources=[{"id": src["id"], "title": src["title"], "url": src["url"]}
                         for src in outcome["sources"]])

        # ---- Everything else (small talk, personal memory, writing tasks). ----
        try:
            relevant_context = await retrieve_context(request.message, limit=6)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=503, detail="Local embedding model unavailable. Check Ollama and nomic-embed-text.") from exc

        memory_context = ""
        if relevant_context:
            context_lines = []
            for score, kind, content, source in relevant_context:
                label = f"memory/{source}" if kind == "memory" else f"document/{source}"
                context_lines.append(f"- [{label}] {content}")
            memory_context = "\n\nRelevant saved context (use only when relevant):\n" + "\n".join(context_lines)

        answer = await ollama_chat([
            {"role": "system", "content": SYSTEM_PROMPT + memory_context},
            *history,
            {"role": "user", "content": request.message},
        ], temperature=0.5)

        if not answer:
            raise HTTPException(
                status_code=502,
                detail="The AI model returned an empty response.",
            )

        with get_db() as db:
            db.execute("""
                INSERT INTO messages (conversation_id, role, content)
                VALUES (?, ?, ?)
            """, (conversation_id, "assistant", answer))
            db.execute("""
                UPDATE conversations
                SET updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (conversation_id,))

        return ChatResponse(
            assistant=answer,
            model=MODEL,
            status="success",
            conversation_id=conversation_id,
        )

    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama error: {exc.response.text[:500]}",
        ) from exc

    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama. Check whether Ollama is running.",
        ) from exc


@app.get("/api/history")
async def get_history(conversation_id: str = "main"):
    with get_db() as db:
        require_conversation(db, conversation_id)
        rows = db.execute("""
            SELECT id, role, content, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id
        """, (conversation_id,)).fetchall()

    return {
        "conversation_id": conversation_id,
        "messages": [dict(row) for row in rows],
    }


@app.delete("/api/history")
async def clear_history(conversation_id: str = "main"):
    with get_db() as db:
        require_conversation(db, conversation_id)
        db.execute(
            "DELETE FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        )
        db.execute("""
            UPDATE conversations
            SET title = 'New chat', updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
        """, (conversation_id,))

    return {"status": "success", "message": "Conversation memory cleared."}


# -----------------------------
# ZEUS Agent Intelligence v0.9
# -----------------------------

AGENT_TOOLS = {
    "get_datetime": "Return the current local server date and time.",
    "calculate": "Evaluate a basic arithmetic expression safely.",
    "search_knowledge": "Search ZEUS saved memories and uploaded documents.",
    "create_note": "Create a plain-text note inside ZEUS/agent_workspace. Requires explicit approval.",
}


def safe_calculate(expression: str):
    """Evaluate arithmetic only; never use eval or execute arbitrary code."""
    if not isinstance(expression, str) or len(expression) > 200:
        raise ValueError("Expression must be a short string.")
    tree = ast.parse(expression, mode="eval")
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
               ast.Pow, ast.USub, ast.UAdd, ast.Load, ast.Tuple)
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError("Only basic arithmetic is allowed.")
        if isinstance(node, ast.Constant) and (not isinstance(node.value, (int, float)) or isinstance(node.value, bool)):
            raise ValueError("Only numeric values are allowed.")
        if isinstance(node, ast.Pow) and isinstance(node, ast.BinOp):
            pass
    def evaluate(node):
        if isinstance(node, ast.Expression): return evaluate(node.body)
        if isinstance(node, ast.Constant): return node.value
        if isinstance(node, ast.UnaryOp):
            value = evaluate(node.operand)
            return -value if isinstance(node.op, ast.USub) else +value
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add): result = left + right
            elif isinstance(node.op, ast.Sub): result = left - right
            elif isinstance(node.op, ast.Mult): result = left * right
            elif isinstance(node.op, ast.Div): result = left / right
            elif isinstance(node.op, ast.FloorDiv): result = left // right
            elif isinstance(node.op, ast.Mod): result = left % right
            elif isinstance(node.op, ast.Pow):
                if abs(right) > 8: raise ValueError("Exponent is too large.")
                result = left ** right
            else: raise ValueError("Unsupported arithmetic operator.")
            if abs(result) > 10**15: raise ValueError("Result is too large.")
            return result
        raise ValueError("Unsupported expression.")
    return evaluate(tree)


def validate_agent_plan(raw_plan):
    if not isinstance(raw_plan, dict):
        raise ValueError("Planner did not return a JSON object.")
    summary = str(raw_plan.get("summary", "Plan created"))[:500]
    steps = raw_plan.get("steps")
    if not isinstance(steps, list) or not steps or len(steps) > 6:
        raise ValueError("Plan must contain between 1 and 6 steps.")
    validated = []
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Invalid plan step.")
        tool = step.get("tool")
        if tool not in AGENT_TOOLS:
            raise ValueError(f"Tool is not allowed: {tool}")
        args = step.get("input", {})
        if not isinstance(args, dict):
            raise ValueError("Tool input must be an object.")
        if tool == "get_datetime":
            args = {}
        elif tool == "calculate":
            expression = args.get("expression")
            # Validate at planning time as well as execution time.
            safe_calculate(expression)
            args = {"expression": expression}
        elif tool == "search_knowledge":
            query = args.get("query")
            if not isinstance(query, str) or not query.strip() or len(query) > 1000:
                raise ValueError("Knowledge search needs a query of up to 1000 characters.")
            args = {"query": query.strip()}
        elif tool == "create_note":
            filename = args.get("filename", "zeus-note.txt")
            content = args.get("content")
            if not isinstance(filename, str) or Path(filename).name != filename or len(filename) > 100:
                raise ValueError("Note filename must be a simple filename.")
            if not filename.lower().endswith(".txt"):
                raise ValueError("Notes must use the .txt extension.")
            if not isinstance(content, str) or not content.strip() or len(content) > 10000:
                raise ValueError("Note content must be 1–10000 characters.")
            args = {"filename": filename, "content": content}
        validated.append({"tool": tool, "input": args, "requires_confirmation": True})
    return {"summary": summary, "steps": validated}


@app.get("/api/agent/tools")
async def list_agent_tools():
    return {"tools": [{"name": name, "description": description,
                       "requires_confirmation": True} for name, description in AGENT_TOOLS.items()]}


@app.post("/api/agent/plan")
async def create_agent_plan(request: AgentPlanRequest):
    planner_prompt = (
        "You are the ZEUS task planner. Use ONLY these tools: " + json.dumps(AGENT_TOOLS) + ". "
        "Return ONLY JSON shaped like {\"summary\":\"...\",\"steps\":[{\"tool\":\"tool_name\",\"input\":{}}]}. "
        "Inputs: get_datetime={}; calculate={\"expression\":\"2+2\"}; "
        "search_knowledge={\"query\":\"...\"}; create_note={\"filename\":\"note.txt\",\"content\":\"...\"}. "
        "Never propose shell commands, arbitrary code, network, email, purchases, deletion, or other tools. "
        "If no listed tool fits, return an empty steps array and explain the limitation. User request: " + request.message
    )
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(f"{OLLAMA_URL}/api/chat", json={
                "model": MODEL,
                "messages": [{"role": "system", "content": "Return strict JSON only. Do not use markdown fences."},
                             {"role": "user", "content": planner_prompt}],
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.1},
            })
            response.raise_for_status()
        content = response.json().get("message", {}).get("content", "")
        raw_plan = json.loads(content)
        plan = validate_agent_plan(raw_plan)
    except (httpx.HTTPError, json.JSONDecodeError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not create a safe agent plan: {str(exc)[:300]}") from exc
    plan_id = str(uuid.uuid4())
    with get_db() as db:
        db.execute("INSERT INTO agent_plans (id, request, plan_json) VALUES (?, ?, ?)",
                   (plan_id, request.message, json.dumps(plan)))
        db.execute("INSERT INTO agent_activity (plan_id, action, status, details) VALUES (?, ?, ?, ?)",
                   (plan_id, "plan_created", "pending", json.dumps({"summary": plan["summary"], "steps": len(plan["steps"])})))
    return {"plan_id": plan_id, "status": "pending_approval", "summary": plan["summary"],
            "steps": plan["steps"], "approval_required": True}


@app.post("/api/agent/execute")
async def execute_agent_plan(request: AgentExecuteRequest):
    with get_db() as db:
        row = db.execute("SELECT * FROM agent_plans WHERE id = ?", (request.plan_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Agent plan not found.")
        if row["status"] != "pending":
            raise HTTPException(status_code=409, detail=f"Plan is already {row['status']}.")
        if not request.approved:
            db.execute("UPDATE agent_plans SET status = 'rejected', executed_at = CURRENT_TIMESTAMP WHERE id = ?", (request.plan_id,))
            db.execute("INSERT INTO agent_activity (plan_id, action, status, details) VALUES (?, ?, ?, ?)",
                       (request.plan_id, "plan_rejected", "rejected", "User declined execution."))
            return {"status": "rejected", "message": "No tools were executed."}
        plan = json.loads(row["plan_json"])

    results = []
    workspace = Path(__file__).with_name("agent_workspace").resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    for step in plan["steps"]:
        tool, args = step["tool"], step["input"]
        try:
            if tool == "get_datetime":
                result = {"datetime": datetime.now().astimezone().isoformat(), "timezone": str(datetime.now().astimezone().tzinfo)}
            elif tool == "calculate":
                result = {"expression": args["expression"], "result": safe_calculate(args["expression"])}
            elif tool == "search_knowledge":
                matches = await retrieve_context(args["query"], limit=5)
                result = {"results": [{"score": round(score, 3), "type": kind, "source": source, "content": content}
                                      for score, kind, content, source in matches]}
            elif tool == "create_note":
                target = (workspace / args["filename"]).resolve()
                if target.parent != workspace:
                    raise ValueError("Invalid note path.")
                if target.exists():
                    raise ValueError("That note already exists; choose a different filename.")
                target.write_text(args["content"], encoding="utf-8")
                result = {"created": True, "filename": target.name, "location": str(target)}
            else:
                raise ValueError("Tool is not available.")
            results.append({"tool": tool, "status": "success", "result": result})
            with get_db() as db:
                db.execute("INSERT INTO agent_activity (plan_id, action, status, details) VALUES (?, ?, ?, ?)",
                           (request.plan_id, tool, "success", json.dumps(result, ensure_ascii=False)[:4000]))
        except Exception as exc:
            results.append({"tool": tool, "status": "error", "error": str(exc)[:300]})
            with get_db() as db:
                db.execute("INSERT INTO agent_activity (plan_id, action, status, details) VALUES (?, ?, ?, ?)",
                           (request.plan_id, tool, "error", str(exc)[:1000]))
            break
    final_status = "executed" if all(item["status"] == "success" for item in results) else "completed_with_errors"
    with get_db() as db:
        db.execute("UPDATE agent_plans SET status = ?, executed_at = CURRENT_TIMESTAMP WHERE id = ?",
                   (final_status, request.plan_id))
    return {"status": final_status, "plan_id": request.plan_id, "results": results}


@app.get("/api/agent/activity")
async def get_agent_activity(limit: int = 50):
    limit = max(1, min(limit, 200))
    with get_db() as db:
        rows = db.execute("SELECT id, plan_id, action, status, details, created_at FROM agent_activity ORDER BY id DESC LIMIT ?",
                          (limit,)).fetchall()
    return {"activity": [dict(row) for row in rows]}




# ZEUS Day 4: local voice transcription
@app.post("/api/voice/transcribe")
async def transcribe_voice(file: UploadFile = File(...)):
    filename = Path(file.filename or "recording.webm").name
    suffix = Path(filename).suffix.lower()
    if suffix not in {".webm", ".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".flac"}:
        raise HTTPException(status_code=400, detail="Unsupported audio format.")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="The audio recording is empty.")
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio recording must be 20 MB or smaller.")
    try:
        import mlx_whisper
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="Local voice support is not installed. Run the Day 4 installer.") from exc
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            temp.write(raw)
            temp_path = temp.name
        from starlette.concurrency import run_in_threadpool
        result = await run_in_threadpool(
            mlx_whisper.transcribe, temp_path,
            path_or_hf_repo="mlx-community/whisper-base-mlx"
        )
        transcript = (result.get("text") or "").strip()
        if not transcript:
            raise HTTPException(status_code=422, detail="No speech was detected. Please try again.")
        return {"text": transcript, "engine": "MLX Whisper (local)", "language": result.get("language")}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Local transcription failed: {str(exc)[:300]}") from exc
    finally:
        if temp_path:
            try:
                os.unlink(temp_path)
            except OSError:
                pass

@app.get("/api/info")
async def assistant_info():
    return {
        "assistant": "ZEUS",
        "version": "1.0.4.1",
        "runtime": "Ollama",
        "model": MODEL,
        "backend": "FastAPI",
        "memory": "SQLite",
        "environment": "Local",
        "multi_chat": True,
        "automatic_memory": "explicit remember commands",
        "semantic_search": True,
        "knowledge_base": True,
        "embedding_model": EMBED_MODEL,
        "agent_tools": True,
        "agent_approval_required": True,
        "voice_input": True,
        "voice_engine": "MLX Whisper (local)",
        "voice_output": "Browser speech synthesis",
    }
