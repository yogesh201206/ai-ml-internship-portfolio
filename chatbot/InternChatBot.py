import json
import os
from datetime import datetime
from urllib import request, error

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")

SYSTEM_PROMPT = (
    "You are a helpful, concise Python assistant for a student AI chatbot assignment. "
    "Answer clearly and stay focused on the user's question."
)


def handle_local_command(user_text: str) -> str | None:
    """Handle deterministic intents before calling the LLM."""
    cleaned = user_text.strip().lower()

    if cleaned in {"/help", "help", "?"}:
        return (
            "Commands: /help (show commands), /clear (reset chat history), "
            "/save (save transcript), /exit or quit (end session). "
            "Otherwise, type any message to chat."
        )
    if cleaned in {"time", "what time is it", "date"}:
        return f"Current local time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    return None


def ask_ollama(messages: list[dict[str, str]], timeout_sec: int = 120) -> str:
    """Send conversation history to local Ollama and return assistant reply."""
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "options": {
            "num_ctx": 2048,
            "num_predict": 250,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            content = body.get("message", {}).get("content", "").strip()
            return content if content else "Received an empty response from the model."
    except error.URLError:
        return (
            f"Could not reach Ollama at {OLLAMA_URL}. "
            "Make sure the Ollama service is running and the model is pulled."
        )
    except TimeoutError:
        return "The response timed out. Try a shorter prompt or check system load."
    except (json.JSONDecodeError, KeyError) as exc:
        return f"Unexpected response format from model server: {exc}"


def save_transcript(history: list[dict[str, str]], output_dir: str = "outputs") -> str:
    """Save chat history to a timestamped text file."""
    os.makedirs(output_dir, exist_ok=True)
    filename = f"chat_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        for msg in history:
            if msg["role"] != "system":
                f.write(f"{msg['role'].upper()}: {msg['content']}\n")
    return filepath


def run_chatbot() -> None:
    """Run the interactive CLI chatbot loop."""
    history: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    print(f"Chatbot initialized (model: {MODEL_NAME}). Type '/help' or 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nSession interrupted. Exiting cleanly.")
            break

        # Handle empty or whitespace-only input
        if not user_input or not user_input.strip():
            print("Bot: Please enter a non-empty message or type '/help'.\n")
            continue

        normalized = user_input.strip()
        if normalized.lower() in {"exit", "quit", "/exit"}:
            print("Bot: Goodbye! Session ended.")
            break

        if normalized.lower() == "/clear":
            history = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("Bot: Conversation history cleared.\n")
            continue

        if normalized.lower() == "/save":
            saved_path = save_transcript(history)
            print(f"Bot: Transcript saved to {saved_path}\n")
            continue

        # Check intent/command first
        cmd_reply = handle_local_command(normalized)
        if cmd_reply is not None:
            print(f"Bot: {cmd_reply}\n")
            continue

        # Append user message, query model, and store assistant reply
        history.append({"role": "user", "content": normalized})
        reply = ask_ollama(history)
        history.append({"role": "assistant", "content": reply})
        print(f"Bot: {reply}\n")


if __name__ == "__main__":
    run_chatbot()
