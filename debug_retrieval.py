"""Diagnostic : affiche les chunks retrouvés et la réponse brute du LLM.

Usage : python debug_retrieval.py "votre question"
"""
import sys

from config import LLM_PROVIDER
from src.retriever import retrieve
from src.generator import build_prompt, select_relevant, _call_groq, _call_ollama

q = " ".join(sys.argv[1:]) or ("Faut-il une autorisation préalable de l'INPDP "
                               "pour un traitement de données de télémédecine ?")
chunks = retrieve(q)
for i, c in enumerate(chunks, 1):
    tag = " (voisin)" if c.get("neighbor") else ""
    print(f"[{i}] {c['source']} | p.{c['page']} | d={c['distance']:.3f}{tag}\n{c['text']}\n")

kept = select_relevant(chunks)
print("Chunks gardés :", len(kept))
call = _call_ollama if LLM_PROVIDER == "ollama" else _call_groq
print("Réponse brute du LLM :", call(build_prompt(q, kept)))
