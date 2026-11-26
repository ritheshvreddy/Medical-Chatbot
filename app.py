from flask import Flask, render_template, request, jsonify, abort
from src.helper import download_hugging_face_embeddings
from src.comparison import answer_metrics, agreement_pct, judge
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from src.prompt import system_prompt
from concurrent.futures import ThreadPoolExecutor
from groq import Groq, RateLimitError
import os
import time

app = Flask(__name__)
load_dotenv()

# =========================
# ENVIRONMENT VARIABLES
# =========================
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

missing_keys = [k for k, v in {
    "PINECONE_API_KEY": PINECONE_API_KEY,
    "GROQ_API_KEY": GROQ_API_KEY,
    "GEMINI_API_KEY": GEMINI_API_KEY,
}.items() if not v]
if missing_keys:
    raise RuntimeError(f"Missing required environment variables: {', '.join(missing_keys)}")

# Set env vars explicitly for downstream SDKs
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["GROQ_API_KEY"] = GROQ_API_KEY
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

# =========================
# PINECONE RETRIEVER (shared by both models)
# =========================
index_name = "medical-chatbot"
embeddings = download_hugging_face_embeddings()

docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# =========================
# PROMPT
# =========================
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

# =========================
# MODELS
# =========================
MODELS = {
    "groq": {
        "label": "Groq (GPT-OSS 20B)",
        "short": "Groq",
        "model_id": "openai/gpt-oss-20b",  # llama-3.1-8b-instant was retired by Groq
        "llm": ChatGroq(model_name="openai/gpt-oss-20b", groq_api_key=GROQ_API_KEY),
    },
    "gemini": {
        "label": "Gemini 2.5 Flash",
        "short": "Gemini",
        "model_id": "gemini-2.5-flash",
        "llm": ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3,
                                      google_api_key=GEMINI_API_KEY),
    },
}
for m in MODELS.values():
    m["chain"] = create_stuff_documents_chain(m["llm"], prompt)
    print(f"🧠 Loaded {m['label']}")

# The judge is deliberately a third model family (neither GPT-OSS nor Gemini),
# so it has no reason to prefer its own style of answer.
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen/qwen3.8-27b")
# Used only when the main judge is rate-limited (Groq free tier allows ~1000 output
# tokens/min for the main judge). Same family as the Groq contestant, so it is labelled.
JUDGE_FALLBACK_MODEL = os.environ.get("JUDGE_FALLBACK_MODEL", "openai/gpt-oss-120b")
judge_client = Groq(api_key=GROQ_API_KEY)


def answer_with(key, question, docs):
    """Run one model on already-retrieved docs; return a result dict (never raises)."""
    m = MODELS[key]
    start = time.perf_counter()
    try:
        answer = m["chain"].invoke({"input": question, "context": docs})
    except Exception as e:  # noqa: BLE001 - surface the failure to the UI
        return {"model": m["label"], "model_id": m["model_id"], "error": f"{type(e).__name__}: {e}"}
    result = {
        "model": m["label"],
        "model_id": m["model_id"],
        "answer": answer,
        "latency_ms": round((time.perf_counter() - start) * 1000),
    }
    result.update(answer_metrics(answer, [d.page_content for d in docs]))
    return result


def serialize_docs(docs):
    return [
        {
            "page": doc.metadata.get("page"),
            "source": os.path.basename(str(doc.metadata.get("source", ""))),
            "text": doc.page_content,
        }
        for doc in docs
    ]


# =========================
# ROUTES - COMPARISON (home)
# =========================
@app.route("/")
def index():
    return render_template("compare.html", judge_model=JUDGE_MODEL)


@app.route("/favicon.ico")
def favicon():
    # Browsers request /favicon.ico directly, regardless of <link> tags.
    return app.send_static_file("img/favicon.ico")


@app.route("/api/compare", methods=["POST"])
def api_compare():
    data = request.get_json(silent=True) or {}
    msg = (data.get("msg") or "").strip()
    if not msg:
        return jsonify({"error": "Please enter a question."}), 400

    # Retrieve once so both models get exactly the same context.
    try:
        docs = retriever.invoke(msg)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"Retrieval failed - {type(e).__name__}: {e}"}), 502

    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        futures = {k: pool.submit(answer_with, k, msg, docs) for k in MODELS}
        results = {k: f.result() for k, f in futures.items()}

    sources = serialize_docs(docs)
    payload = {"question": msg, "models": results, "sources": sources}

    ok = {k: r for k, r in results.items() if "answer" in r}
    if len(ok) == 2:
        payload["agreement_pct"] = agreement_pct(ok["groq"]["answer"], ok["gemini"]["answer"])
        judge_args = (msg, sources, {k: r["answer"] for k, r in ok.items()},
                      {k: m["short"] for k, m in MODELS.items()})
        try:
            payload["analysis"] = judge(judge_client, JUDGE_MODEL, *judge_args)
        except RateLimitError:
            try:
                analysis = judge(judge_client, JUDGE_FALLBACK_MODEL, *judge_args)
                analysis["judge_note"] = (
                    f"The main judge ({JUDGE_MODEL}) was busy, so this was scored by the "
                    f"fallback judge, which is from the same model family as the Groq answer."
                )
                payload["analysis"] = analysis
            except Exception as e:  # noqa: BLE001
                payload["analysis_error"] = f"Judge failed - {type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001
            payload["analysis_error"] = f"Judge failed - {type(e).__name__}: {e}"
    else:
        payload["analysis_error"] = "Comparison needs both models to answer."

    return jsonify(payload)


# =========================
# ROUTES - INDIVIDUAL CHATS (/groq, /gemini)
# =========================
@app.route("/<model_key>")
def chat(model_key):
    if model_key not in MODELS:
        abort(404)
    return render_template("chat.html", model_name=MODELS[model_key]["label"],
                           endpoint=f"/{model_key}/ask")


@app.route("/<model_key>/ask", methods=["POST"])
def chat_ask(model_key):
    if model_key not in MODELS:
        abort(404)
    msg = request.form["msg"]
    docs = retriever.invoke(msg)
    return MODELS[model_key]["chain"].invoke({"input": msg, "context": docs})


# =========================
# APP ENTRYPOINT
# =========================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"🔥 MediBrain running on http://127.0.0.1:{port}  (compare: /, Groq: /groq, Gemini: /gemini)")
    app.run(host="0.0.0.0", port=port, threaded=True)
