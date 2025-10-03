import os
import shutil
import logging
import warnings
import uvicorn
from typing import Dict, List
from bson import ObjectId

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi import HTTPException
from database import pdf_collection, ensure_chat_collection, db 
from models import AskRequest, ChatHistoryResponse, ChatMessage 
from datetime import datetime

# ---------- Quiet mode (only keep Uvicorn request lines) ----------
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

# Silence library loggers (keep uvicorn default)
for name in [
    "sentence_transformers",
    "transformers",
    "httpx",
    "huggingface_hub",
]:
    logging.getLogger(name).setLevel(logging.ERROR)

# Hide specific warnings
try:
    from langchain_core._api.deprecation import LangChainDeprecationWarning
    warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)
except Exception:
    pass
warnings.filterwarnings(
    "ignore",
    message="`clean_up_tokenization_spaces`.*",
    category=FutureWarning,
    module="transformers.*",
)
warnings.filterwarnings(
    "ignore",
    message="No sentence-transformers model found.*",
    category=UserWarning,
)

# ---------- LangChain imports ----------
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# Ollama forward-ref bug fix (Pydantic v2)
from langchain_core.caches import BaseCache     
from langchain_core.callbacks import Callbacks 
from langchain_community.llms import Ollama
Ollama.model_rebuild()

from database import pdf_collection

OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
print(f"[INFO] Using Ollama at {OLLAMA_API_BASE}")

# ---------- Paths ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
VECTOR_DIR = os.path.join(BASE_DIR, "vectorstore")
RAW_MODEL_DIR = os.path.join(BASE_DIR, "models", "all-MiniLM-L6-v2")  #offline folder
SBERT_MODEL_DIR = os.path.join(BASE_DIR, "models", "all-MiniLM-L6-v2-sbert")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VECTOR_DIR, exist_ok=True)
os.makedirs(os.path.dirname(RAW_MODEL_DIR), exist_ok=True)

def ensure_sbert_model_dir(raw_dir: str, out_dir: str) -> str:
    """Create SBERT-format folder (with modules.json) once, if missing."""
    if os.path.isfile(os.path.join(raw_dir, "modules.json")):
        return raw_dir
    if os.path.isfile(os.path.join(out_dir, "modules.json")):
        return out_dir
    try:
        from sentence_transformers import SentenceTransformer, models
        transformer = models.Transformer(raw_dir)
        pooling = models.Pooling(
            transformer.get_word_embedding_dimension(),
            pooling_mode_mean_tokens=True,
        )
        sbert = SentenceTransformer(modules=[transformer, pooling])
        sbert.save(out_dir)  
        return out_dir
    except Exception:
       
        return raw_dir

MODEL_DIR = ensure_sbert_model_dir(RAW_MODEL_DIR, SBERT_MODEL_DIR)

# ---------- Global embeddings (loaded once) ----------
EMBEDDINGS = HuggingFaceEmbeddings(
    model_name=MODEL_DIR,
    model_kwargs={"device": "cpu"},                # set 'cuda' if GPU available
    encode_kwargs={"normalize_embeddings": False},
)

# ---------- App ----------
app = FastAPI(title="PDF QA Backend (Quiet Logs)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:3000",  "http://13.201.219.151:3000", "https://llm-notebook.galaxbiotech.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Prompt ----------
custom_prompt = PromptTemplate.from_template(
    """
Answer the following question using ONLY the context provided below.
If the context does not contain the answer, respond with "I don’t know".

Be clear and concise. Do not make up or assume information.

Context:
{context}

Question:
{question}
"""
)

# ---------- Routes ----------
@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    dest = os.path.join(UPLOAD_DIR, file.filename)
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    coll_name = await ensure_chat_collection(file.filename)

    result = await pdf_collection.insert_one({
        "filename": file.filename,
        "collection": coll_name,
        "created_at": datetime.utcnow(),
    })
    return {"message": "PDF uploaded", "id": str(result.inserted_id), "collection": coll_name}

@app.get("/pdfs")
async def get_all_pdfs(q: str | None = None):
    items = []
    query = {}
    if q and q.strip():
        query = {"filename": {"$regex": q.strip(), "$options": "i"}}

    async for doc in pdf_collection.find(query):
        items.append({
            "id": str(doc.get("_id")),
            "filename": doc.get("filename", ""),
        })
    return items


@app.post("/embed-pdf")
async def embed_pdf(data: Dict):
    pdf_id = data.get("pdf_id")
    if not pdf_id:
        raise HTTPException(status_code=400, detail="Missing pdf_id")

    doc = await pdf_collection.find_one({"_id": ObjectId(pdf_id)})
    if not doc:
        raise HTTPException(status_code=404, detail="PDF not found")

    filepath = os.path.join(UPLOAD_DIR, doc["filename"])
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="File not found on disk")

    loader = PyPDFLoader(filepath)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise HTTPException(status_code=400, detail="PDF has no readable text")

    vs = FAISS.from_documents(chunks, EMBEDDINGS)
    vs_path = os.path.join(VECTOR_DIR, pdf_id)
    os.makedirs(vs_path, exist_ok=True)
    vs.save_local(vs_path)
    return {"message": "PDF embedded successfully", "pdf_id": pdf_id}

@app.post("/ask")
async def ask_question(req: AskRequest):
    pdf_id = req.pdf_id
    question = (req.question or "").strip()
    if not pdf_id or not question:
        raise HTTPException(status_code=400, detail="Missing pdf_id or question")

    # locate vector store
    vs_path = os.path.join(VECTOR_DIR, pdf_id)
    if not os.path.isdir(vs_path):
        raise HTTPException(status_code=404, detail="Vector store not found. Call /embed-pdf first.")

    # load FAISS
    db_vs = FAISS.load_local(vs_path, EMBEDDINGS, allow_dangerous_deserialization=True)

    # QA with Ollama
    llm = Ollama(
        model="mistral",
        temperature=0,
        base_url=OLLAMA_API_BASE
    )
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=db_vs.as_retriever(search_type="mmr", search_kwargs={"k": 5}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": custom_prompt},
    )

    result = qa.invoke({"query": question})
    answer = (result.get("result") or "").strip()
    sources = result.get("source_documents", [])
    source_info = [{"source": d.metadata.get("source"), "page": d.metadata.get("page")} for d in sources]

    # Save Q/A
    doc = {
        "question": question,
        "answer": answer,
        "sources": source_info,
        "created_at": datetime.utcnow(),
    }
    meta = await pdf_collection.find_one({"_id": ObjectId(pdf_id)})
    coll_name = meta.get("collection")
    await db[coll_name].insert_one(doc)

    return JSONResponse({"answer": answer})


@app.get("/chats/{pdf_id}", response_model=ChatHistoryResponse)
async def get_chats(pdf_id: str):
    try:
        _id = ObjectId(pdf_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid pdf_id")

    meta = await pdf_collection.find_one({"_id": _id})
    if not meta:
        raise HTTPException(status_code=404, detail="PDF not found")

    coll_name = meta.get("collection") or await ensure_chat_collection(meta.get("filename", "untitled.pdf"))

    cursor = db[coll_name].find({}, sort=[("created_at", 1)])
    messages: List[ChatMessage] = []
    async for item in cursor:
        t = item.get("created_at", datetime.utcnow())
        q = str(item.get("question", ""))
        a = str(item.get("answer", ""))
        if q:
            messages.append(ChatMessage(role="user", text=q, created_at=t))
        if a:
            messages.append(ChatMessage(role="assistant", text=a, created_at=t))
    return ChatHistoryResponse(pdf_id=pdf_id, messages=messages)

@app.delete("/pdfs/{pdf_id}")
async def delete_pdf(pdf_id: str):
    logging.info(f"[DELETE] /pdfs/{pdf_id}")
    try:
        _id = ObjectId(str(pdf_id).strip())
    except Exception:
        raise HTTPException(status_code=400, detail=f"Invalid pdf_id: {pdf_id}")
    doc = await pdf_collection.find_one({"_id": _id})
    if not doc:
        doc = await pdf_collection.find_one({"id": str(pdf_id)})

    if not doc:
        raise HTTPException(
            status_code=404,
            detail=f"PDF not found in DB. id={pdf_id}. "
                   f"Check if FE is hitting same backend/DB and item still exists."
        )

    filename = doc.get("filename", "")
    file_path = os.path.join(UPLOAD_DIR, filename)

    try:
        if os.path.isfile(file_path):
            os.remove(file_path)
            logging.info(f"[DELETE] File removed: {file_path}")
        else:
            logging.info(f"[DELETE] File already missing: {file_path}")
    except Exception as ex:
        logging.warning(f"[DELETE] File removal error: {ex}")

    vs_path = os.path.join(VECTOR_DIR, str(_id))
    try:
        if os.path.isdir(vs_path):
            shutil.rmtree(vs_path)
            logging.info(f"[DELETE] Vector store removed: {vs_path}")
        else:
            logging.info(f"[DELETE] Vector store not found: {vs_path}")
    except Exception as ex:
        logging.warning(f"[DELETE] Vector removal error: {ex}")

    res = await pdf_collection.delete_one({"_id": _id})
    if res.deleted_count == 0:
        await pdf_collection.delete_one({"id": str(pdf_id)})

    return {"message": "PDF deleted", "id": pdf_id}

if __name__ == "__main__":
    uvicorn.run("main:app",host="0.0.0.0", port=3002, reload=True)

