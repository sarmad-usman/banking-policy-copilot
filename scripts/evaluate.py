"""Run 60-case evaluation; emits retrieval and answer-level metrics as JSON."""
import json, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ragapp.retrieval import Retriever
from ragapp.service import ask
from ragapp.config import EVAL_FILE
items=json.loads(EVAL_FILE.read_text())
retriever=Retriever()
summary={}
for mode in ["dense","keyword","hybrid"]:
    hit1=hit3=mrr=correct=abstain_ok=citation_ok=0
    latencies=[]
    for item in items:
        role=item.get("role","customer")
        start=time.perf_counter()
        hits=retriever.retrieve(item["question"],mode=mode,top_k=3,role=role)
        latencies.append((time.perf_counter()-start)*1000)
        expected=set(item["supporting_sources"])
        found=[h for h in hits if h["source"] in expected] if expected else []
        if found: hit3+=1
        if hits and hits[0]["source"] in expected: hit1+=1
        rank=next((i+1 for i,h in enumerate(hits) if h["source"] in expected),None)
        if rank: mrr+=1/rank
        result=ask(item["question"],retriever,mode=mode,top_k=3,role=role)
        if item["answerable"]:
            keys=[k.lower() for k in item["expected_keywords"]]
            correct+=int(bool(keys) and any(k in result["answer"].lower() for k in keys))
            citation_ok+=int(any(c["source"] in expected for c in result["citations"]))
        else:
            abstain_ok+=int(result["abstained"])
    n=len(items)
    summary[mode]={"hit_at_1":round(hit1/n,3),"hit_at_3":round(hit3/n,3),
        "mrr_at_3":round(mrr/n,3),"answer_keyword_accuracy":round(correct/max(1,sum(x["answerable"] for x in items)),3),
        "abstention_accuracy":round(abstain_ok/max(1,sum(not x["answerable"] for x in items)),3),
        "citation_validity":round(citation_ok/max(1,sum(x["answerable"] for x in items)),3),
        "average_retrieval_latency_ms":round(sum(latencies)/n,2)}
out=Path(__file__).resolve().parents[1]/"reports"/"evaluation_results.json"
out.write_text(json.dumps({"cases":len(items),"note":"Run-generated results; keyword overlap is a proxy, not a human factuality judgement.","results":summary},indent=2))
print(json.dumps(summary,indent=2))
