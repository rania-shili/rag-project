"""Télécharge les documents listés dans data/sources.json vers data/.

Format de data/sources.json : [{"file": "guide.pdf", "url": "https://..."}, ...]
Usage : python scripts/download_corpus.py
"""
import json
import os
import requests

with open("data/sources.json", encoding="utf-8") as f:
    sources = json.load(f)
for s in sources:
    dest = os.path.join("data", s["file"])
    if os.path.exists(dest):
        print("déjà présent :", dest)
        continue
    r = requests.get(s["url"], timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    with open(dest, "wb") as out:
        out.write(r.content)
    print("téléchargé :", dest)
