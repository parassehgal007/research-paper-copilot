import pymupdf4llm
import chromadb
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


def _sha256_file(path:Path)->str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)

    return hasher.hexdigest()

def _load_manifest(manifest_path: Path) -> dict:
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _save_manifest(manifest_path: Path, manifest: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")



def ingest_pdfs(
    data_dir: str = "./data",
    collection_name: str = "Documents",
    chroma_path: str = "./chromadb",
    reindex: bool = False
) -> dict[str, int]:
    
    dir = Path(data_dir)
    pdf_files = sorted(dir.glob("*.pdf"))
    stats = {
        "files_seen": len(pdf_files),
        "files_ingested": 0,
        "files_skipped": 0,
        "chunks_upserted": 0,
    }
    if not pdf_files:
        return stats
    manifest_path = Path(chroma_path) / "ingest_manifest.json"
    manifest = {} if reindex else _load_manifest(manifest_path)
    docs = []
    for pdf_path in pdf_files:
        file_hash = _sha256_file(pdf_path)
        prev_entry = manifest.get(pdf_path.name)

        if not reindex and prev_entry and prev_entry.get("sha256") == file_hash:
            stats["files_skipped"] += 1
            continue
        
        pages = pymupdf4llm.to_markdown(str(pdf_path),page_chunks = True)
        for page_idx,page_data in enumerate(pages,start=1):
            text = page_data["text"] if isinstance(page_data,dict) else str(page_data)
            metadata = {"source":pdf_path.name,"page":page_idx}
            docs.append(Document(
                page_content = text,
                metadata = metadata
            ))
    if not docs:
        return stats
    split = RecursiveCharacterTextSplitter(
        chunk_size = 800,
        chunk_overlap = 150
    )
    chunks = split.split_documents(docs)
        
    
    text = [chunk.page_content for chunk in chunks]

    
    model = SentenceTransformer("BAAI/bge-base-en-v1.5")
    text_embed = model.encode(
        text,
        batch_size=32,
        normalize_embeddings = True
    ).tolist()
    
    ids = []
    documents = []
    metadatas = []

    for chunk_idx, chunk in enumerate(chunks):
        source = chunk.metadata["source"]
        page = chunk.metadata["page"]

        ids.append(f"{source}::p{page}::c{chunk_idx}")
        documents.append(chunk.page_content)
        metadatas.append({
            "source": source,          
            "page": int(page),         
            "chunk_index": chunk_idx,  
        })

     
    chroma = chromadb.PersistentClient(
        path = chroma_path,

    )
    collection = chroma.get_or_create_collection(name = collection_name, metadata = {"hnsw:space":"cosine"})
    collection.delete(where={"source":pdf_path.name})
    collection.upsert(
        documents = text,
        embeddings = text_embed,
        metadatas = metadatas,
        ids = ids
    )

    manifest[pdf_path.name] = {
            "sha256": file_hash,
            "chunks": len(chunks),
            "ingested_at": datetime.now(timezone.utc).isoformat(),
        }

    stats["files_ingested"] += 1
    stats["chunks_upserted"] += len(chunks)

    _save_manifest(manifest_path, manifest)

    return stats

