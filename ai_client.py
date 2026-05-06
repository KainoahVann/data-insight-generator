from groq import Groq

from config import GROQ_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS
from prompts import SYSTEM_PROMPT


# Instantiate client
_client = Groq()


# interface

def generate_report(prompt: str) -> str:
    try:
        completion = _client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
        )
        return completion.choices[0].message.content

    except Exception as exc:
        return _friendly_error(exc)


# error handling

def _friendly_error(exc: Exception) -> str:
    msg = str(exc).lower()

    if "api_key" in msg or "authentication" in msg:
        return (
            "ERROR: Groq API key not found. "
            "Run: export GROQ_API_KEY='your_key'  then restart the app."
        )
    if "rate_limit" in msg:
        return (
            "ERROR: Groq rate limit hit (30 req/min on the free tier). "
            "Wait a moment and try again."
        )

    return f"ERROR: {exc}"