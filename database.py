from motor.motor_asyncio import AsyncIOMotorClient
import os, re
from datetime import datetime

MONGO_URI = os.getenv("MONGO_URI", "mongodb://llm_notebook_usr:qwerasdf1234@13.201.219.151:27017/?authSource=llm_notebook_db")
client = AsyncIOMotorClient(MONGO_URI)

db = client["llm_notebook_db"]
pdf_collection = db["pdf_files"]

_SLUG_RE = re.compile(r"[^a-z0-9]+")

def slugify_filename(filename: str) -> str:
    base = filename.rsplit(".", 1)[0].lower()
    slug = _SLUG_RE.sub("_", base).strip("_")
    slug = slug[:110]
    return f"chats_{slug or 'untitled'}"

async def ensure_chat_collection(filename: str) -> str:
    """Return collection name for this filename and ensure it exists."""
    coll_name = slugify_filename(filename)
    try:
        await db[coll_name].create_index("created_at")
    except Exception:
        pass
    return coll_name
