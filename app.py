import os
from dotenv import load_dotenv
load_dotenv()

import streamlit as st

from src.classifier import classify_customer_persona
from src.rag_pipeline import LocalRAGPipeline
from src.generator import generate_adaptive_response

st.title("Persona-Adaptive Support Agent — Demo")

st.markdown("Small demo UI. Replace KB files in `data/` and run ingestion before using for real queries.")

query = st.text_area("User message", value="Our production API key stopped working with a 401 Unauthorized block.")

if st.button("Classify & Retrieve"):
    st.info("Classifying message...")
    persona_result = classify_customer_persona(query)
    st.json(persona_result)

    st.info("Initializing retriever (may require chromadb + embeddings)...")
    rag = LocalRAGPipeline()
    try:
        context = rag.retrieve_context(query)
        st.write("Retrieved context:")
        st.json(context)
    except Exception as e:
        st.error(f"Retriever unavailable: {e}")
        context = []

    st.info("Generating adaptive response...")
    out = generate_adaptive_response(query, persona_result.get("persona", "Frustrated User"), context)
    if out.get("escalated"):
        st.error("Escalated to human: see handoff summary below")
        st.json(out.get("handoff_summary"))
    else:
        st.success("Generated response:")
        st.text(out.get("response"))
