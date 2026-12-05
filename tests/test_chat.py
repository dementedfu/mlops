# автор: Ильяков Максим, МО25-1м

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from service import app as flask_app


@pytest.fixture()
def chat_client(tmp_path, monkeypatch):
    calls = []

    class OllamaHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, data))
            if self.path == "/api/embed":
                inputs = data["input"] if isinstance(data["input"], list) else [data["input"]]
                embeddings = []
                for value in inputs:
                    if "метро" in value.casefold():
                        embeddings.append([1.0, 0.0, 0.0])
                    elif "лоджия" in value.casefold():
                        embeddings.append([0.0, 1.0, 0.0])
                    else:
                        embeddings.append([0.0, 0.0, 1.0])
                payload = {"model": data["model"], "embeddings": embeddings}
                status = 200
            elif any("сбой" in msg["content"] for msg in data["messages"]):
                payload, status = {"error": "mock unavailable"}, 503
            else:
                answer = "До метро пять минут [a1]."
                if any("уточни" in msg["content"] for msg in data["messages"]):
                    answer = "Подходят [a1] и [not-in-context]."
                elif any("перечисли" in msg["content"] for msg in data["messages"]):
                    answer = "[a1]"
                payload = {
                    "model": data["model"], "done": True,
                    "prompt_eval_count": 26, "eval_count": 8,
                    "message": {"role": "assistant", "content": answer},
                }
                status = 200
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode("utf-8"))

    catalog = tmp_path / "catalog.jsonl"
    listings = [
        {"id": "a1", "title": "Студия у метро", "description": "До метро пять минут."},
        {"id": "b1", "title": "Двухкомнатная квартира", "description": "Есть лоджия."},
    ]
    catalog.write_text(
        "\n".join(json.dumps(listing, ensure_ascii=False) for listing in listings), encoding="utf-8"
    )
    with ThreadingHTTPServer(("127.0.0.1", 0), OllamaHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setitem(flask_app.config, "CHAT_CATALOG_PATH", str(catalog))
        monkeypatch.setitem(flask_app.config, "OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setitem(flask_app.tokens, "chat-test-token", "chat_test_user")
        monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
        try:
            with flask_app.app.test_client() as client:
                yield client, calls
        finally:
            server.shutdown()
            thread.join()


def test_chat_uses_retrieved_context_and_returns_sources(chat_client):
    client, calls = chat_client
    assert client.get("/chat").status_code == 200
    headers = {"Authorization": "Bearer chat-test-token"}

    response = client.post("/api/chat", json={"question": "Есть квартира у метро?"}, headers=headers)

    assert response.status_code == 200
    assert "пять минут" in response.json["answer"]
    assert response.json["sources"] == [{"id": "a1", "title": "Студия у метро"}]
    assert [path for path, _ in calls] == ["/api/embed", "/api/embed", "/api/chat"]
    messages = calls[-1][1]["messages"]
    assert messages[0]["role"] == "system"
    assert "До метро пять минут" in messages[-1]["content"]
    assert "лоджия" not in messages[-1]["content"]


def test_chat_does_not_generate_without_context_or_accept_invalid_questions(chat_client):
    client, calls = chat_client
    headers = {"Authorization": "Bearer chat-test-token"}
    assert client.post("/api/chat", json={"question": "метро"}).status_code == 401
    assert client.post("/api/chat", json={"question": " "}, headers=headers).status_code == 400
    assert client.post("/api/chat", json={"question": "а" * 1001}, headers=headers).status_code == 400
    assert not calls

    response = client.post("/api/chat", json={"question": "Какая погода?"}, headers=headers)

    assert response.status_code == 200
    assert response.json["sources"] == []
    assert "не найдено" in response.json["answer"]
    assert [path for path, _ in calls] == ["/api/embed", "/api/embed"]


def test_chat_reports_unavailable_ollama(chat_client):
    client, calls = chat_client
    response = client.post(
        "/api/chat", json={"question": "сбой метро"}, headers={"Authorization": "Bearer chat-test-token"}
    )

    assert response.status_code == 503
    assert "недоступен" in response.json["error"]
    assert calls[-1][0] == "/api/chat"


@pytest.mark.parametrize("question", ["уточни про метро", "перечисли квартиры у метро"])
def test_chat_replaces_an_answer_with_unretrieved_or_bare_citations(chat_client, question):
    client, _ = chat_client
    response = client.post(
        "/api/chat", json={"question": question}, headers={"Authorization": "Bearer chat-test-token"}
    )

    assert response.status_code == 200
    assert "not-in-context" not in response.json["answer"]
    assert "До метро пять минут" in response.json["answer"]
    assert response.json["sources"] == [{"id": "a1", "title": "Студия у метро"}]
