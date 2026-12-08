import streamlit as st, requests
API=st.sidebar.text_input("API URL","http://127.0.0.1:8000")
role=st.sidebar.selectbox("Demo role",["customer","bank_staff","compliance"])
mode=st.sidebar.selectbox("Retrieval mode",["hybrid","dense","keyword"])
top_k=st.sidebar.slider("Top-k",1,10,4)
category=st.sidebar.selectbox("Document category",["All","account_opening","cards_payments","loans_credit","digital_security","complaints_fees"])
st.title("Banking Knowledge Assistant")
st.caption("Answers are limited to the synthetic policy documents supplied with this project.")
q=st.text_area("Ask a banking policy question",placeholder="What should I do if my debit card is stolen?")
if st.button("Ask",type="primary",disabled=len(q.strip())<5):
    try:
        r=requests.post(API+"/ask",json={"question":q,"mode":mode,"top_k":top_k,
            "category":None if category=="All" else category},headers={"X-User-Role":role},timeout=40)
        r.raise_for_status(); data=r.json()
        st.write(data["answer"])
        if data["abstained"]: st.warning("The assistant abstained because sufficient evidence was not found.")
        st.caption(f"Latency: {data['latency_ms']} ms · Retrieval: {data['retrieval_mode']}")
        for c in data["citations"]:
            with st.expander(f'{c["label"]} · {c["source"]} · {c["chunk_id"]}'):
                st.write(c["snippet"])
    except requests.RequestException as e: st.error(f"Could not reach the API: {e}")
st.divider()
st.subheader("Authorized sources")
try:
    src=requests.get(API+"/sources",headers={"X-User-Role":role},timeout=10).json()["sources"]
    st.write(f"{len(src)} available documents")
    st.dataframe([{"file":x["source"],"category":x["display_category"],"version":x["version"],
                   "effective date":x["effective_date"]} for x in src],use_container_width=True)
except Exception: st.info("Start the API to view the authorized source list.")
st.subheader("Upload a document")
upload=st.file_uploader("PDF, DOCX, TXT, CSV or Markdown (bank staff/compliance only)",
                        type=["pdf","docx","txt","csv","md"])
if upload and st.button("Upload and index"):
    try:
        r=requests.post(API+"/upload",files={"file":(upload.name,upload.getvalue())},
                        headers={"X-User-Role":role},timeout=120)
        r.raise_for_status(); st.success("Document uploaded and indexed.")
    except requests.RequestException as e: st.error(f"Upload failed: {e}")
