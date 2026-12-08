from fastapi.testclient import TestClient
from ragapp.api import app
client=TestClient(app)
def test_health(): assert client.get("/health").status_code==200
def test_empty_question_rejected(): assert client.post("/ask",json={"question":""}).status_code==422
def test_invalid_mode_rejected():
    assert client.post("/ask",json={"question":"What is a debit card?","mode":"magic"}).status_code==422
def test_customer_cannot_upload():
    r=client.post("/upload",files={"file":("x.txt",b"hello","text/plain")},headers={"X-User-Role":"customer"})
    assert r.status_code==403
def test_executable_upload_rejected():
    r=client.post("/upload",files={"file":("bad.exe",b"no","application/octet-stream")},headers={"X-User-Role":"bank_staff"})
    assert r.status_code==415
def test_unknown_role_rejected():
    assert client.get("/sources",headers={"X-User-Role":"root"}).status_code==403

def test_restricted_source_not_listed_for_customer():
    rows=client.get("/sources",headers={"X-User-Role":"customer"}).json()["sources"]
    assert "loans_credit_05.csv" not in {x["source"] for x in rows}
