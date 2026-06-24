"""
ollama_client.py — talks to Ollama running on your machine.

Ollama exposes an HTTP API on http://localhost:11434 when it's running.
This file is a thin wrapper around that API so the rest of our code can just
call generate(prompt, model) and get text back.
"""

import requests


OLLAMA_URL = "http://localhost:11434"

# Context window per model. Ollama defaults to 2048 if not set — way too small
# for a 7-table schema prompt. Set explicitly per model role.
MODEL_CTX = {
    "mistral-nemo:12b":    8192,   # SQL generation + retry
    "qwen2.5-coder:7b":    8192,   # critic + diagnosis
    "llama3.2:3b":         4096,   # intent guard + disambiguation
    "llama3.1:8b":         4096,   # response polish
    "nomic-embed-text":    8192,   # embeddings (handled separately)
}
DEFAULT_CTX = 4096


def generate(prompt: str, model: str = "llama3.1:8b") -> str:
    """Send a prompt to Ollama and return the model's text response."""
    num_ctx = MODEL_CTX.get(model, DEFAULT_CTX)
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_ctx": num_ctx},
            },
            timeout=300,
        )
        response.raise_for_status()
        data = response.json()
        # Ollama can return a 200 with an error field instead of response
        if "error" in data:
            raise RuntimeError(f"Ollama error: {data['error']}")
        return data["response"]
    except requests.exceptions.Timeout:
        raise RuntimeError(
            f"Ollama timed out after 300s generating with {model}. "
            f"The prompt may be too large (num_ctx={num_ctx})."
        )
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_URL}. Is it running?"
        )


def is_ollama_running() -> bool:
    """Quick health check — is Ollama actually up?"""
    try:
        requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        return True
    except requests.exceptions.RequestException:
        return False


if __name__ == "__main__":
    # Run this file directly to test the connection
    print("Checking Ollama...")
    if not is_ollama_running():
        print("❌ Ollama is not running. Start it and try again.")
        exit(1)

    print("✅ Ollama is running. Sending test prompt...")
    reply = generate("Say hello in one short sentence.")
    print(f"\nModel said: {reply}")
