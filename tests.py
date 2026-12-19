"""Exécute les 5 tests de la fiche (T1-T5) et produit results/tests_results.md.

Usage : python tests.py   (tests.json doit être à la racine du projet)
Les erreurs réseau / limites de débit de l'API sont réessayées automatiquement.
"""
import json
import time

from src.retriever import retrieve
from src.generator import generate_answer


def answer_with_retry(question, retrieved, attempts=3):
    last_error = None
    for i in range(1, attempts + 1):
        try:
            return generate_answer(question, retrieved)
        except Exception as e:                      # 429, coupure réseau, timeout...
            last_error = e
            print(f"  ! tentative {i}/{attempts} échouée : {type(e).__name__}: {e}")
            time.sleep(8 * i)
    return f"ERREUR API : {type(last_error).__name__}: {last_error}", []


def main():
    with open("tests.json", encoding="utf-8") as f:
        tests = json.load(f)
    lines = ["| Test | Question | Réponse attendue | Réponse générée | Distance min | Sources |",
             "|---|---|---|---|---|---|"]
    for t in tests:
        retrieved = retrieve(t["question"])
        answer, used = answer_with_retry(t["question"], retrieved)
        srcs = ", ".join(sorted({f"{c['source'][:50]} p.{c['page']}" for c in used})) or "aucune"
        dmin = min(c["distance"] for c in retrieved)
        cell = lambda s: s.replace("|", "/").replace("\n", " ")
        lines.append(f"| {t['id']} | {cell(t['question'])} | {cell(t['expected'])} | "
                     f"{cell(answer)} | {dmin:.3f} | {srcs} |")
        print(f"\n[{t['id']}] {t['question']}\n  distances : "
              f"{[round(c['distance'], 3) for c in retrieved]}\n  -> {answer}\n  sources : {srcs}")
        time.sleep(2)                                # évite la limite de débit
    with open("results/tests_results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\nRésultats écrits dans results/tests_results.md")


if __name__ == "__main__":
    main()
