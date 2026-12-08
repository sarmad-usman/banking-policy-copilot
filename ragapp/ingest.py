"""Document ingestion: loaders -> cleaning -> RecursiveCharacterTextSplitter -> persistent Chroma."""
import hashlib, json, re
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader, CSVLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from .config import DOCS_DIR, CHROMA_DIR, MANIFEST, EMBEDDING_MODEL

def clean_text(text: str) -> str:
    text = re.sub(r"(?im)^\s*(page\s+\d+\s+of\s+\d+|confidential\s*[-|].*)\s*$", "", text)
    return re.sub(r"\s+", " ", text).strip()

def load_one(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".pdf": loader = PyPDFLoader(str(path))
    elif suffix == ".docx": loader = Docx2txtLoader(str(path))
    elif suffix == ".csv": loader = CSVLoader(str(path), encoding="utf-8")
    elif suffix in {".txt", ".md"}: loader = TextLoader(str(path), encoding="utf-8")
    else: raise ValueError(f"Unsupported file type: {suffix}")
    docs = loader.load()
    for d in docs:
        d.page_content = clean_text(d.page_content)
        category = "_".join(path.stem.split("_")[:2]) if path.stem.startswith(("account_opening","cards_payments","loans_credit","digital_security","complaints_fees")) else path.stem.split("_")[0]
        allowed = "bank_staff,compliance" if path.name == "loans_credit_05.csv" else "customer,bank_staff,compliance"
        d.metadata.update({"source": path.name, "category": category,
                           "version": "1.0", "effective_date": "2026-01-01",
                           "allowed_roles": allowed})
    return docs

def build_index(force=False):
    files = sorted(p for p in DOCS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".pdf",".docx",".txt",".md",".csv"})
    if not files: raise RuntimeError("No supported documents found.")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    old = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    if old.get("hashes") == hashes and CHROMA_DIR.exists() and not force:
        return {"status":"unchanged","documents":len(files),"message":"Existing index reused; no re-embedding performed."}
    loaded=[]
    for p in files: loaded.extend(load_one(p))
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100,
        separators=["\n\n","\n",". "," ",""])
    chunks = splitter.split_documents(loaded)
    for i,c in enumerate(chunks):
        c.metadata["chunk_id"] = f'{c.metadata["source"]}#c{i+1:03d}'
        c.metadata["chunk_index"] = i
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL,
        model_kwargs={"device":"cpu"}, encode_kwargs={"normalize_embeddings":True})
    if CHROMA_DIR.exists():
        import shutil; shutil.rmtree(CHROMA_DIR)
    store = Chroma.from_documents(chunks, embeddings, persist_directory=str(CHROMA_DIR),
                                  collection_name="banking_knowledge")
    MANIFEST.parent.mkdir(parents=True,exist_ok=True)
    MANIFEST.write_text(json.dumps({"hashes":hashes,"embedding_model":EMBEDDING_MODEL,
        "chunk_size":600,"chunk_overlap":100,"chunks":len(chunks)},indent=2))
    return {"status":"built","documents":len(files),"chunks":len(chunks),"embedding_model":EMBEDDING_MODEL}

if __name__ == "__main__":
    print(build_index())
