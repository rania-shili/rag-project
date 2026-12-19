"""Interface Streamlit de l'assistant documentaire RAG. Usage : streamlit run app.py"""
import streamlit as st

from config import TOP_K, MAX_DISTANCE
from src.retriever import retrieve
from src.generator import generate_answer, NO_INFO

st.set_page_config(page_title="Assistant documentaire RAG", page_icon="📚")
st.title("📚 Assistant documentaire RAG")

if "history" not in st.session_state:
    st.session_state.history = []          # historique conservé pendant la session

with st.sidebar:
    st.header("Paramètres")
    k = st.slider("Top-k (chunks récupérés)", 1, 10, TOP_K)
    diag = st.checkbox("Mode diagnostic (afficher les chunks récupérés)")
    st.caption(f"Seuil de distance cosinus : {MAX_DISTANCE}")
    if st.button("Effacer l'historique"):
        st.session_state.history = []

question = st.text_input("Posez votre question sur le corpus")
if st.button("Envoyer") and question.strip():
    try:
        with st.spinner("Recherche et génération en cours..."):
            retrieved = retrieve(question, k=k)
            answer, used = generate_answer(question, retrieved)
        st.session_state.history.append(
            {"question": question, "answer": answer, "used": used, "retrieved": retrieved})
    except Exception as e:
        st.error(f"Erreur : {e}")

for h in reversed(st.session_state.history):
    st.markdown(f"**🧑 Question :** {h['question']}")
    if h["answer"] == NO_INFO:
        st.warning(h["answer"])
    else:
        st.markdown(f"**🤖 Réponse :** {h['answer']}")
        sources = sorted({(c["source"], c["page"]) for c in h["used"]})
        st.markdown("**Sources :** " + " ; ".join(f"{s} (p. {p})" for s, p in sources))
    if diag:
        st.markdown("**Chunks récupérés (diagnostic)**")
        for i, c in enumerate(h["retrieved"], start=1):
            voisin = " (chunk voisin)" if c.get("neighbor") else ""
            with st.expander(f"[{i}] {c['source']} - p.{c['page']} - distance {c['distance']:.3f}{voisin}"):
                st.write(c["text"])
    st.divider()
