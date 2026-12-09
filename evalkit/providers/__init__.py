"""Model providers. Built-in presets are OpenAI-compatible endpoints; `mock` is offline."""

PRESETS: dict[str, dict] = {
    # 127.0.0.1, not localhost: on Windows "localhost" resolves to ::1 first, and servers that listen on IPv4 only
    # (Ollama's default) make every request wait ~2 s for the IPv6 attempt to fail (measured 2.0 s vs 0.03 s)
    "ollama": {"base_url": "http://127.0.0.1:11434/v1"},
    "vllm": {"base_url": "http://127.0.0.1:8000/v1"},
    "lmstudio": {"base_url": "http://127.0.0.1:1234/v1"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY"},
    "together": {"base_url": "https://api.together.xyz/v1", "api_key_env": "TOGETHER_API_KEY"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "api_key_env": "GROQ_API_KEY"},
}
