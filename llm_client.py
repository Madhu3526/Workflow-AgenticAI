import os
from typing import Optional

PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def ask_llm(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
    if PROVIDER == "ollama":
        try:
            import ollama
        except ImportError as exc:
            raise RuntimeError(
                "Ollama Python package is missing. Run: pip install ollama"
            ) from exc

        try:
            response = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={"temperature": temperature},
            )
            return response["message"]["content"].strip()
        except Exception as exc:
            raise RuntimeError(
                f"Could not call Ollama model '{OLLAMA_MODEL}'. "
                "Check that Ollama is running and the model is downloaded. "
                f"Original error: {exc}"
            ) from exc

    if PROVIDER == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add your Groq API key to the environment."
            )
        try:
            from groq import Groq
        except ImportError as exc:
            raise RuntimeError(
                "Groq Python package is missing. Run: pip install groq"
            ) from exc

        try:
            client = Groq(api_key=api_key)
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            raise RuntimeError(f"Groq request failed: {exc}") from exc

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{PROVIDER}'. Choose 'ollama' or 'groq'."
    )


def extract_json(text: str):
    import json

    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to locate the outermost JSON object or array.
        starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i >= 0]
        if not starts:
            raise
        start = min(starts)
        end = max(cleaned.rfind("}"), cleaned.rfind("]"))
        if end < start:
            raise
        return json.loads(cleaned[start:end + 1])
