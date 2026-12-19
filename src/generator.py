"""Étapes 7 et 8 : augmentation du prompt et génération de la réponse avec sources."""
import os
import requests

from config import (LLM_PROVIDER, GROQ_MODEL, OLLAMA_MODEL, OLLAMA_URL,
                    TEMPERATURE, MAX_DISTANCE)

NO_INFO = "Information insuffisante dans le corpus pour répondre à cette question."

PROMPT_TEMPLATE = """Tu es un assistant documentaire. Réponds à partir du CONTEXTE ci-dessous.
Règles :
- Utilise toutes les informations pertinentes du contexte, même si elles ne sont que partielles.
- Réponds exactement "{no_info}" uniquement si le contexte ne contient aucun élément permettant de répondre.
- N'utilise aucune connaissance extérieure et n'invente rien.
- Réponds dans la langue de la question, de façon claire et concise.
- Cite les passages utilisés avec leur numéro, par exemple [1], [2].

CONTEXTE :
{context}

QUESTION : {question}

RÉPONSE :"""


def select_relevant(chunks, max_distance: float = MAX_DISTANCE):
    """Garde uniquement les chunks suffisamment proches de la question."""
    return [c for c in chunks if c["distance"] <= max_distance]


def build_prompt(question: str, chunks) -> str:
    """Étape 7 : Context Augmentation."""
    context = "\n\n".join(
        f"[{i}] (source : {c['source']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )
    return PROMPT_TEMPLATE.format(no_info=NO_INFO, context=context, question=question)


def _call_groq(prompt: str) -> str:
    from groq import Groq
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY manquante : copiez .env.example en .env et renseignez-la.")
    resp = Groq(api_key=key).chat.completions.create(
        model=GROQ_MODEL, temperature=TEMPERATURE,
        messages=[{"role": "user", "content": prompt}])
    return resp.choices[0].message.content.strip()


def _call_ollama(prompt: str) -> str:
    r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=300, json={
        "model": OLLAMA_MODEL, "stream": False,
        "options": {"temperature": TEMPERATURE},
        "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def generate_answer(question: str, chunks):
    """Étape 8 : retourne (réponse, chunks réellement utilisés comme sources)."""
    relevant = select_relevant(chunks)
    if not relevant:                       # garde-fou n°1 : retrieval trop éloigné
        return NO_INFO, []
    prompt = build_prompt(question, relevant)
    answer = _call_ollama(prompt) if LLM_PROVIDER == "ollama" else _call_groq(prompt)
    if NO_INFO.lower() in answer.lower():  # garde-fou n°2 : le LLM refuse lui-même
        return NO_INFO, []
    return answer, relevant
