from fastapi import FastAPI, HTTPException, UploadFile, File, Header
from pydantic import BaseModel, Field
from pathlib import Path
import time, hashlib, json
from .config import DOCS_DIR, ROOT, EVAL_FILE
from .service import ask as rag_ask
from .retrieval import Retriever
from .ingest import build_index

app=FastAPI(title="Banking Knowledge Assistant",version="1.0.0")
retriever=None
metrics={"requests":0,"answered":0,"abstained":0,"latency_ms":[]}

class AskRequest(BaseModel):
    question:str=Field(min_length=5,max_length=1000)
    mode:str="hybrid"
    top_k:int=Field(default=4,ge=1,le=10)
    category:str|None=None
class AskResponse(BaseModel):
    question:str; answer:str; abstained:bool; citations:list; latency_ms:float; retrieval_mode:str

def get_retriever():
    global retriever
    if retriever is None:
        try: retriever=Retriever()
        except Exception as e: raise HTTPException(503,"Search index is not ready. Run the ingestion command first.")
    return retriever

def role_from_header(x_user_role):
    role=(x_user_role or "customer").strip().lower()
    if role not in {"customer","bank_staff","compliance"}: raise HTTPException(403,"Role is not permitted.")
    return role

@app.get("/health")
def health():
    return {"status":"ok","index_ready":(ROOT/"storage/chroma").exists()}

@app.post("/ask",response_model=AskResponse)
def ask(req:AskRequest,x_user_role:str|None=Header(default="customer")):
    if req.mode not in {"dense","keyword","hybrid"}: raise HTTPException(422,"Unsupported retrieval mode.")
    role=role_from_header(x_user_role)
    start=time.perf_counter()
    try:
        result=rag_ask(req.question,get_retriever(),req.mode,req.top_k,req.category,role)
    except HTTPException: raise
    except Exception:
        raise HTTPException(502,"The knowledge service could not complete the request.")
    latency=(time.perf_counter()-start)*1000
    metrics["requests"]+=1; metrics["answered"]+=int(not result["abstained"]); metrics["abstained"]+=int(result["abstained"])
    metrics["latency_ms"].append(latency)
    return AskResponse(question=req.question,answer=result["answer"],abstained=result["abstained"],
        citations=result["citations"],latency_ms=round(latency,2),retrieval_mode=req.mode)

@app.get("/sources")
def sources(x_user_role:str|None=Header(default="customer")):
    role=role_from_header(x_user_role)
    rows=json.loads((DOCS_DIR/"metadata.json").read_text())
    # Metadata permissions are checked server-side, not hidden only in the UI.
    return {"sources":[r for r in rows if role in r["allowed_roles"] or role=="compliance"]}

@app.post("/upload")
async def upload(file:UploadFile=File(...),x_user_role:str|None=Header(default="bank_staff")):
    role=role_from_header(x_user_role)
    if role not in {"bank_staff","compliance"}: raise HTTPException(403,"Only bank staff may upload documents.")
    suffix=Path(file.filename or "").suffix.lower()
    if suffix not in {".pdf",".docx",".txt",".md",".csv"}: raise HTTPException(415,"Unsupported file type.")
    content=await file.read()
    if not content: raise HTTPException(400,"Empty files are not accepted.")
    if len(content)>5*1024*1024: raise HTTPException(413,"File exceeds the 5 MB limit.")
    safe_name=Path(file.filename).name
    if safe_name in {"",".",".."}: raise HTTPException(400,"Invalid filename.")
    target=DOCS_DIR/safe_name
    if target.exists(): raise HTTPException(409,"A document with this filename already exists.")
    target.write_bytes(content)
    try:
        result=build_index(force=True)
        global retriever; retriever=None
        return {"status":"indexed","filename":safe_name,"result":result}
    except Exception:
        target.unlink(missing_ok=True)
        raise HTTPException(400,"The document could not be parsed or indexed.")

@app.get("/metrics")
def get_metrics():
    vals=metrics["latency_ms"]
    return {"requests":metrics["requests"],"answered":metrics["answered"],"abstained":metrics["abstained"],
            "average_latency_ms":round(sum(vals)/len(vals),2) if vals else 0}
