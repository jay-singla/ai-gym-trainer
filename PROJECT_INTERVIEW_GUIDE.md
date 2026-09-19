# AI Gym Trainer - Interview Guide

## 1. PROJECT OVERVIEW

### What is it?
**AI Gym Trainer** is a voice-enabled chatbot that acts as a personal fitness trainer. It combines:
- **LLM Agent** (Google Gemini or Ollama) for natural conversations
- **RAG Database** for exercise recommendations
- **Adaptive Difficulty Engine** for progressive training
- **User Profiles & Persistence** with SQLite

**Live Demo:** https://web-production-a6883.up.railway.app/

### Core Value Proposition
The app personalizes workouts by:
1. **Building custom workout plans** based on user's target muscle groups
2. **Auto-progressively difficulty** (beginner → intermediate → expert) based on 7-day training history
3. **Avoiding repetition** within a 7-day window
4. **Providing step-by-step instructions** with images for each exercise

---

## 2. ARCHITECTURE & TECH STACK

### Frontend
- **Single Page App (SPA)** served by FastAPI
- HTML/CSS/JavaScript chatbot UI
- Profile page showing:
  - Avatar, height, weight
  - Muscle distribution pie chart
  - Date-wise workout history
  - Clear history button

### Backend Stack
| Component | Technology |
|-----------|------------|
| **Framework** | FastAPI + Uvicorn (async Python web server) |
| **Database** | SQLite (accounts, profiles, workout logs) |
| **Vector DB** | Custom NumPy-based (embeddings.npy + JSON metadata) |
| **Embeddings** | Sentence Transformers (all-MiniLM-L6-v2) or HF Inference API |
| **LLM** | Google Gemini (cloud) or Ollama (local) |
| **Language** | Python 3.10+ |

### Deployment
- **Local:** `uvicorn app.main:app --host 127.0.0.1 --port 8000`
- **Production:** Deployed to Railway (PaaS)

---

## 3. CORE COMPONENTS

### 3.1 LLM Agent (`app/agent/`)
**Role:** Owns the entire conversation flow and calls tools as needed

**How it Works:**
1. User sends a message (e.g., "Give me 10 shoulder exercises")
2. Agent receives **system prompt** with strict instructions
3. Agent decides which tool to call: `plan_workout`, `plan_weekly_workout`, or `find_exercise`
4. Tool executes RAG search + progression logic
5. Agent presents results to user in natural language
6. Agent guides user through exercises step-by-step

**Key Constraints (from System Prompt):**
- Call `plan_workout` **exactly ONCE** per daily request
- Call `plan_weekly_workout` **exactly ONCE** per weekly request
- **Never invent exercises** — only use tool results
- **Honor exact numbers** — if user asks for 20 shoulder exercises, fetch 20
- Keep replies natural and conversational

**Three Tools:**
1. **`plan_workout`** → Single day, one or more muscle groups
2. **`plan_weekly_workout`** → 7-day plan distributed across muscles
3. **`find_exercise`** → Lookup specific exercise by name

---

### 3.2 RAG Store (`app/rag_store.py`)

**Local Vector Database Design:**
- **No external vector DB** (Pinecone, Weaviate, Milvus, etc.)
- **In-memory NumPy arrays** for speed
- **Three files** in `rag_db/`:
  - `embeddings.npy` — vectorized exercises (numpy binary)
  - `index.json` — exercise IDs
  - `exercises.json` — full metadata (name, instructions, images, etc.)

**Similarity Search Flow:**

```
User Query: "shoulder exercises for strength"
    ↓
Embed query using Sentence Transformers
    ↓
Compute cosine similarity: query_vec · exercise_vecs / (||query|| · ||exercise||)
    ↓
Sort by cosine score (descending)
    ↓
Apply keyword boosting:
  - +0.18 if primary muscle in query
  - +0.08 if secondary muscle in query
  - +0.05 if exercise name matches
  - +0.04 if difficulty matches
    ↓
Filter by level (beginner/intermediate/expert) if requested
    ↓
Exclude exercises served in last 7 days
    ↓
Return top-k exercises with final score
```

**Cosine Similarity Formula:**
```
scores = (embedding_matrix @ query_vector) / (norms_matrix * query_norm)
```
- Normalized dot product → scores in 0–1 range
- Efficient matrix multiplication via NumPy

---

### 3.3 Exercise Lookup (`find_by_name`)

**When user asks for a specific exercise:**
```python
Query: "barbell curls"
    ↓
Tier 1: Exact match (normalized)
  "barbell curls" == "Barbell Curls".lower().strip()
  ✓ Returns immediately
    ↓
(if no exact match)
Tier 2: Substring match
  if "barbell curls" in "Barbell Curls" or vice versa
  ✓ Returns immediately
    ↓
(if no substring)
Tier 3: Token overlap (linear count, NOT similarity)
  target_tokens = {"barbell", "curls"}
  exercise_tokens = {"barbell", "bench"}
  overlap = 1
  ✓ Returns exercise with highest token count
    ↓
Return None if no match found
```

**Key Difference:** No semantic similarity here — pure token matching for name lookups.

---

### 3.4 Embedding Model (`app/embeddings.py`)

**Default Model:** `sentence-transformers/all-MiniLM-L6-v2`
- ~90 MB, downloads on first run
- ~1.5 min to compute embeddings for 1000+ exercises
- Runs locally or via HuggingFace Inference API

**Two Modes:**

| Mode | Setup | Speed | Cost |
|------|-------|-------|------|
| **Local** | `EMBED_MODE=local` | Fast (CPU/GPU) | Free |
| **API** | `EMBED_MODE=api` + `HF_TOKEN` | Slower (network latency) | Paid API |

**Text Preparation:**
- For BGE models: prefix "query: " or "passage: " for semantic awareness
- For others: use text as-is
- Normalize vectors (L2 normalization)

---

### 3.5 Adaptive Difficulty Engine (`app/progression.py`)

**State Machine (7-day sliding window):**

```
No history / gap > 7 days → [beginner]
                ↓
    {beginner} → [beginner, intermediate]
                ↓
{beginner, intermediate} → [intermediate]
                ↓
  {intermediate} → [intermediate, expert]
                ↓
{intermediate, expert} → [intermediate, expert] (cap)
```

**Logic:**
1. Query workout log for last 7 days for a muscle
2. Find most recent training day (strictly before today)
3. Extract levels used that day
4. Apply state machine to determine next levels
5. Split requested exercises evenly across the levels

**Example:**
```
User: "10 shoulder exercises" (no level specified)
Last shoulder workout: intermediate (3 days ago)
State machine: intermediate → [intermediate, expert]
Plan: 5 intermediate + 5 expert exercises
Exclude: All shoulders from last 7 days
```

---

### 3.6 User Management & Persistence (`app/storage.py`)

**SQLite Schema:**

| Table | Purpose | Key Fields |
|-------|---------|-----------|
| `users` | Accounts | id, username, password_hash, salt, created_at |
| `profiles` | User data | user_id, height_cm, weight_kg, avatar_path, updated_at |
| `auth_tokens` | Session tokens | token, user_id, created_at |
| `workout_log` | Exercise history | user_id, muscle, level, exercise_name, day, timestamp |

**Key Features:**
- **Never deletes workout logs** (needed for history view & progression)
- **Per-user isolation** (each user sees only their data)
- **Connections opened per call** (thread-safe under FastAPI workers)
- **Foreign key constraints** for referential integrity

**Token-based Auth:**
1. Register: hash password with salt
2. Login: verify password, issue auth token
3. Protected endpoints require valid token

---

## 4. END-TO-END FLOW

### Scenario 1: User Requests Workout

```
User Message: "I want 10 shoulder and 10 chest exercises, beginner"
                ↓
Agent reads system prompt, recognizes daily workout request
                ↓
Agent calls plan_workout(
  muscles=["shoulder", "chest"],
  counts=[10, 10],
  level="beginner",
  user_id=123
)
                ↓
plan_workout execution:
  1. Embed: "shoulder exercises", "chest exercises"
  2. RAG search for each:
     - Cosine similarity + keyword boost
     - Filter level="beginner"
     - Exclude exercises in user's 7-day history
     - Return 10 unique exercises each
  3. Log to workout_log (for progression)
  4. Return with images & instructions
                ↓
Agent presents results: "Here's your 10 shoulder and 10 chest exercises today..."
Agent asks: "Ready to start the first exercise?"
                ↓
User: "Yes"
                ↓
Agent: "Let's do [Exercise Name]. Here's how: Step 1... Step 2..."
Agent: "Ready for the next one?"
```

### Scenario 2: User Searches Specific Exercise

```
User Message: "Show me how to do barbell curls"
                ↓
Agent calls find_exercise(name="barbell curls")
                ↓
find_by_name execution:
  1. Normalize: "barbell curls"
  2. Exact match? No
  3. Substring match? No
  4. Token overlap? Yes (both "barbell" and "curls" present)
  5. Return exercise object
                ↓
Agent: "Great choice! Here's Barbell Curls..."
```

### Scenario 3: Weekly Plan

```
User Message: "Build me a weekly plan for back, chest, and legs"
                ↓
Agent calls plan_weekly_workout(
  muscles=["back", "chest", "legs"],
  counts=[],
  level="",
  user_id=123
)
                ↓
Distribution:
  - 3 muscles over 7 days
  - 15 exercises per day (split across that day's muscles)
  - Schedule: back, back+chest, chest, chest+legs, legs, legs+back, back
                ↓
Agent presents: "Monday: 15 back exercises. Tuesday: 7 chest, 8 back..."
```

---

## 5. KEY FEATURES & DESIGN DECISIONS

### Why No External Vector DB?
- **NumPy-based approach is simple & sufficient:**
  - No network latency
  - No third-party service dependency
  - Entire database loads into memory (~100 MB for 1000+ exercises)
  - O(n) cosine similarity is fast enough

### Why Cosine Similarity + Keyword Boosting?
- **Hybrid approach balances:**
  - Semantic relevance (cosine similarity)
  - Keyword specificity (boost for muscle names, exercise types)
  - Example: Query "shoulder" gets shoulder-specific exercises first

### Why 7-Day Window?
- **Sweet spot for progression:**
  - Long enough to challenge users (force adaptation)
  - Short enough to avoid staleness (allow repeats of favorites)
  - Matches typical weekly workout routines

### Why Multiple LLM Providers?
- **Flexibility:**
  - Ollama (local): free, no API key, offline-capable
  - Gemini (cloud): powerful, always up-to-date, paid but generous free tier
  - Fallback if one provider fails

---

## 6. TESTING STRATEGY

**Test Suite:** Pytest covering:
- `test_rag_store.py` — Cosine similarity, keyword boosting, find_by_name
- `test_embeddings.py` — Vector generation & normalization
- `test_progression.py` — State machine, 7-day window logic
- `test_agent_tools.py` — plan_workout, find_exercise, exclusions
- `test_api.py` — FastAPI endpoints (register, login, chat, history)
- `test_storage.py` — SQLite persistence

**Test Data:** Fake exercise fixtures with realistic metadata

---

## 7. DEPLOYMENT CONSIDERATIONS

### Environment Variables
```bash
# LLM Provider
AGENT_PROVIDER=gemini | ollama
GEMINI_API_KEY=<key>
OLLAMA_BASE_URL=http://localhost:11434

# Embeddings
EMBED_MODE=local | api
HF_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBED_OFFLINE=1

# Workout Defaults
DAILY_EXERCISE_TOTAL=15
MAX_EXERCISES_PER_GROUP=30

# Logging
LOG_LEVEL=INFO | DEBUG
```

### Production Checklist
✓ Build RAG index: `python -m scripts.build_embeddings`
✓ Verify SQLite accessible at `user_data/trainer.db`
✓ Set `EMBED_OFFLINE=1` for faster startup
✓ Use cloud LLM (Gemini) instead of local Ollama for reliability
✓ Enable CORS for cross-origin requests
✓ Implement rate limiting for API endpoints

---

## 8. INTERVIEW TALKING POINTS

### Strengths
1. **Personalized progression** — Auto-difficulty based on 7-day history is elegant
2. **Efficient RAG** — NumPy-based without external DB keeps it simple & fast
3. **Deterministic lookup** — Exact→substring→token-count prevents ambiguity
4. **Modular design** — Separation of concerns (agent, RAG, progression, storage)
5. **Flexible LLM** — Supports both local & cloud providers

### Technical Depth
- **Vector math:** Cosine similarity, L2 normalization
- **State machines:** Progression levels as finite states
- **Full-text search:** Token-based name matching
- **Concurrency:** SQLite under concurrent workers
- **Auth:** Password hashing with salt, token-based sessions

### Potential Improvements
- **Approximate NN search** (e.g., FAISS) for very large datasets
- **Caching layer** for frequent queries
- **User-generated playlists** (favorite exercises)
- **Social features** (friend workouts, leaderboards)
- **Injury tracking** (exclude problematic exercises)

---

## 9. QUICK REFERENCE

### File Structure
```
app/main.py              → FastAPI routes
app/agent/tools.py       → Workout planning logic
app/agent/providers.py   → LLM interface (Gemini/Ollama)
app/rag_store.py         → Vector search + name lookup
app/embeddings.py        → Text vectorization
app/progression.py       → Adaptive difficulty
app/storage.py           → SQLite persistence
app/auth.py              → User authentication
```

### Critical APIs
- `search_exercises(query_embedding, query_text, top_k, level, exclude_names)`
- `find_by_name(name)` → Returns single exercise or None
- `next_level_plan(user_id, muscle, today, count)` → [("beginner", 5), ("intermediate", 5)]
- `run_plan_workout(muscles, counts, level, user_id, today)`
- `recent_logs(user_id, muscle, since_day)` → 7-day window history

