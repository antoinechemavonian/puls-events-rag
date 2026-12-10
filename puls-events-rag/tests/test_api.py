import pytest
from fastapi.testclient import TestClient

from api import main


class FakeChain:
    def invoke(self, question):
        if "boom" in question:
            raise RuntimeError("détail interne secret")
        return {"answer": f"Réponse à : {question}",
                "sources": [{"event_id": "1", "titre": "Concert", "url": "http://x",
                             "ville": "Paris",
                             "date_debut": "2025-12-01T20:00:00+00:00",
                             "date_fin": "2025-12-01T22:00:00+00:00"}]}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "load_chain", lambda: FakeChain())
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_ask_ok(client):
    r = client.post("/ask", json={"question": "Un concert de jazz ?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("Réponse à")
    assert body["sources"][0]["titre"] == "Concert"


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "   "},
                                     {"question": "x" * 501}, {}, {"q": "mauvais champ"}])
def test_ask_requetes_invalides(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_ask_erreur_interne_non_exposee(client):
    r = client.post("/ask", json={"question": "boom"})
    assert r.status_code == 502
    assert "secret" not in r.text


def test_ask_sans_index(monkeypatch):
    monkeypatch.setattr(main, "load_chain", lambda: None)
    with TestClient(main.app) as c:
        assert c.get("/health").json()["status"] == "index_missing"
        assert c.post("/ask", json={"question": "jazz"}).status_code == 503


def test_rebuild_desactive_sans_cle(client, monkeypatch):
    monkeypatch.delenv("REBUILD_API_KEY", raising=False)
    assert client.post("/rebuild", headers={"X-API-Key": "x"}).status_code == 503


def test_rebuild_refuse_mauvaise_cle(client, monkeypatch):
    monkeypatch.setenv("REBUILD_API_KEY", "secret")
    assert client.post("/rebuild").status_code == 401
    assert client.post("/rebuild", headers={"X-API-Key": "faux"}).status_code == 401


def test_rebuild_accepte_puis_conflit(client, monkeypatch):
    monkeypatch.setenv("REBUILD_API_KEY", "secret")
    monkeypatch.setattr(main, "run_rebuild", lambda: main.rebuild_lock.release())
    headers = {"X-API-Key": "secret"}
    assert client.post("/rebuild", headers=headers).status_code == 202
    main.rebuild_lock.acquire()                      # simule une reconstruction en cours
    try:
        assert client.post("/rebuild", headers=headers).status_code == 409
    finally:
        main.rebuild_lock.release()
