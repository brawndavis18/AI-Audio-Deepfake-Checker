# detector/transcriber.py
import os
from typing import Tuple, Optional

from openai import OpenAI

OPENAI_MODEL_STT = os.environ.get("OPENAI_STT_MODEL", "gpt-4o-mini-transcribe")  # speech->text
OPENAI_MODEL_CHAT = os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini")           # explanation

_client: Optional[OpenAI] = None

def _client_once() -> OpenAI:
    global _client
    if _client is None:
        # relies on OPENAI_API_KEY in env
        _client = OpenAI()
    return _client

def transcribe(audio_path: str) -> Tuple[str, str]:
    """
    Transcribe an audio file and return (text, language).
    On any error, returns ("", "unknown") so the app still works.
    """
    try:
        client = _client_once()
        with open(audio_path, "rb") as f:
            tr = client.audio.transcriptions.create(
                model=OPENAI_MODEL_STT,
                file=f
            )
        text = (getattr(tr, "text", None) or "").strip()
        lang = getattr(tr, "language", None) or 'en'
        return text, lang
    except Exception:
        return "", "unknown"

def explain(prob: float, transcript_text: str) -> str:
    """
    Produce a short, presentation-ready explanation that references
    the acoustic score and the transcript.
    Returns "" on error.
    """
    try:
        client = _client_once()
        system_msg = (
            "You help a student demo a voice deepfake detector. "
            "Write 3–5 concise, professional sentences based on the transcript "
            "and the acoustic AI-likelihood score. Explain how combining "
            "transcript analysis with acoustic detection helps reliability. "
            "Avoid overclaiming and include one caveat about limitations."
        )
        user_msg = f"Transcript:\n{transcript_text or '[no speech detected]'}\n\n" \
                   f"Acoustic AI-likelihood score: {prob:.2f} (>=0.50 ⇒ AI)."

        resp = client.chat.completions.create(
            model=OPENAI_MODEL_CHAT,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.4,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return ""
