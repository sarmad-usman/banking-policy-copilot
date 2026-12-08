"""Dense, BM25 and RRF hybrid retrieval with pre-retrieval role filtering."""
import re
from rank_bm25 import BM25Okapi
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from .config import CHROMA_DIR, EMBEDDING_MODEL

class Retriever:
    def __init__(self):
        if not CHROMA_DIR.exists(): raise RuntimeError("Index missing. Run python -m ragapp.ingest first.")
        self.embeddings=HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL,
            model_kwargs={"device":"cpu"},encode_kwargs={"normalize_embeddings":True})
        self.store=Chroma(persist_directory=str(CHROMA_DIR),embedding_function=self.embeddings,
                          collection_name="banking_knowledge")
        data=self.store.get(include=["documents","metadatas"])
        self.texts=data["documents"]; self.metas=data["metadatas"]
        self.bm25=BM25Okapi([self.tokens(t) for t in self.texts])

    @staticmethod
    def tokens(text): return re.findall(r"[a-z0-9]+",text.lower())

    def permitted(self, meta, role):
        roles=set((meta.get("allowed_roles") or "customer,bank_staff,compliance").split(","))
        return role in roles or role=="compliance"

    def retrieve(self, query, mode="hybrid", top_k=4, category=None, role="customer"):
        top_k=max(1,min(int(top_k),10))
        # Enforce role and category restrictions before any candidate reaches generation.
        allowed=[i for i,m in enumerate(self.metas) if self.permitted(m,role)
                 and (not category or m.get("category")==category)]
        if not allowed: return []
        dense_docs=self.store.similarity_search_with_relevance_scores(query,k=min(len(allowed),max(top_k*4,20)))
        dense=[(d.metadata.get("chunk_id"),float(s)) for d,s in dense_docs
               if self.permitted(d.metadata,role) and (not category or d.metadata.get("category")==category)]
        qtokens=self.tokens(query)
        scores=self.bm25.get_scores(qtokens)
        sparse=sorted([(self.metas[i].get("chunk_id"),float(scores[i])) for i in allowed],
                      key=lambda x:x[1],reverse=True)[:max(top_k*4,20)]
        dense_ids=[x[0] for x in dense]; sparse_ids=[x[0] for x in sparse]
        if mode=="dense": ranked=dense
        elif mode=="keyword": ranked=sparse
        elif mode=="hybrid":
            fused={}
            for listing in (dense_ids,sparse_ids):
                for rank,cid in enumerate(listing,1): fused[cid]=fused.get(cid,0)+1/(60+rank)
            ranked=sorted(fused.items(),key=lambda x:x[1],reverse=True)
        else: raise ValueError("mode must be dense, keyword or hybrid")
        by_id={m.get("chunk_id"):(t,m) for t,m in zip(self.texts,self.metas)}
        output=[]
        for cid,score in ranked:
            if cid not in by_id: continue
            txt,meta=by_id[cid]
            output.append({"chunk_id":cid,"source":meta.get("source"),"category":meta.get("category"),
                "version":meta.get("version"),"effective_date":meta.get("effective_date"),
                "score":float(score),"text":txt})
            if len(output)>=top_k: break
        return output
