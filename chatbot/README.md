# Local Python AI Chatbot (`InternChatBot.py`)

A terminal-based conversational AI chatbot in Python that combines deterministic intent/command routing with local LLM inference via the Ollama REST API.

## Features
- **Hybrid Intent + LLM Architecture:** Resolves built-in commands (`/help`, `/clear`, `/save`, `time`, `exit`) instantaneously before querying the local model.
- **Multi-Turn Conversation Memory:** Maintains session history (`system`, `user`, `assistant`) for context-aware replies.
- **Graceful Error Handling:** Handles blank inputs, server connection errors (`URLError`), timeouts (`TimeoutError`), and keyboard interrupts cleanly without crashing.
- **Transcript Persistence:** Exports session logs to timestamped files in `outputs/` using `/save`.

## Prerequisites
- Python 3.10+ (uses Python standard library only: `urllib`, `json`, `os`, `datetime`)
- [Ollama](https://ollama.com/) running locally on `http://localhost:11434`
- A local model pulled (default: `qwen2.5-coder:7b`):
  ```bash
  ollama pull qwen2.5-coder:7b
