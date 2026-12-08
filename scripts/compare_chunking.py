"""Compare required recursive chunk configurations on the same document corpus."""
import sys, json, re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ragapp.ingest import load_one
from langchain_text_splitters import RecursiveCharacterTextSplitter
root=Path(__file__).resolve().parents[1]
files=[p for p in (root/"data/documents").iterdir() if p.suffix in {".pdf",".docx",".txt",".md",".csv"}]
docs=[]
for p in files: docs.extend(load_one(p))
questions=json.loads((root/"data/evaluation/evaluation_questions.json").read_text())
answerable=[q for q in questions if q["answerable"]]
rows=[]
for name,size,overlap in [("A",300,50),("B",600,100),("C",1000,150)]:
    splitter=RecursiveCharacterTextSplitter(chunk_size=size,chunk_overlap=overlap,separators=["\\n\\n","\\n",". "," ",""])
    chunks=splitter.split_documents(docs)
    hit1=hit3=rr=0
    for q in answerable:
        terms=set(re.findall(r"[a-z0-9]+"," ".join(q["expected_keywords"]).lower()))
        ranked=sorted(chunks,key=lambda d:len(terms & set(re.findall(r"[a-z0-9]+",d.page_content.lower()))),reverse=True)
        relevant=[i+1 for i,d in enumerate(ranked[:3]) if Path(d.metadata["source"]).name in q["supporting_sources"]]
        if relevant: hit3+=1; rr+=1/min(relevant)
        if 1 in relevant: hit1+=1
    n=len(answerable)
    rows.append({"configuration":name,"chunk_size":size,"overlap":overlap,"chunks":len(chunks),
                 "hit_at_1":round(hit1/n,3),"hit_at_3":round(hit3/n,3),"mrr_at_3":round(rr/n,3)})
out=root/"reports"/"chunking_comparison.json"; out.write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
