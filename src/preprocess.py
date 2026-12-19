"""Étape 2 (suite) : nettoyage du texte extrait."""
import re


def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")               # traits d'union conditionnels
    text = text.replace("\u00a0", " ")              # espaces insécables
    text = re.sub(r"-\n(\w)", r"\1", text)          # mots coupés en fin de ligne
    text = re.sub(r"(?<![\n.!?:;])\n(?!\n)", " ", text)  # retours à la ligne au milieu d'une phrase
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?:[.…_]\s?){4,}", " ", text)   # points de conduite (sommaire, « Mes notes »)
    return text.strip()
