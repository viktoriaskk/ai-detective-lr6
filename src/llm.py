import json
from urllib.error import URLError
from urllib.request import Request, urlopen

from .schemas import Answer

HOST = "http://127.0.0.1:11434"
MODEL = "qwen2.5:7b"
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 32768, "num_predict": 512}


class Unavailable(RuntimeError):
    pass


def call_api(path, body=None, timeout=600):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    request = Request(HOST + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except (OSError, URLError, ValueError) as exc:
        raise Unavailable(f"Ollama: {exc}") from exc


def model_digest():
    for m in call_api("/api/tags", timeout=10).get("models", []):
        if m["name"] == MODEL and m.get("digest"):
            return m["digest"]
    raise Unavailable(f"Загрузите модель командой ollama pull {MODEL}")


def payload(system, q, context):
    return {"model": MODEL, "stream": False, "format": Answer.model_json_schema(), "options": OPTIONS,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": f"{q.question_id}. {q.question}\n\nДосье\n{context.text}"}]}
