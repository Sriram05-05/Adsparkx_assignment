import os
from typing import List, Dict
import json
try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None

from . import config


def generate_handoff_summary(user_query: str, persona: str, context_chunks: List[Dict]) -> str:
    handoff = {
        "persona": persona,
        "detected_issue": (user_query[:200] + "...") if len(user_query) > 200 else user_query,
        "retrieved_sources": [c.get("source") for c in context_chunks],
        "confidence_score": max([c.get("score", 0.0) for c in context_chunks]) if context_chunks else 0.0,
        "recommended_action": "Investigate logs and contact user if needed."
    }
    return json.dumps(handoff, indent=2)


def generate_adaptive_response(user_query: str, persona: str, context_chunks: List[Dict]) -> Dict:
    """Generate response or escalate if confidence low."""
    best_score = max([c.get("score", 0.0) for c in context_chunks]) if context_chunks else 0.0
    if best_score < config.ESCALATION_THRESHOLD or not context_chunks:
        return {
            "escalated": True,
            "response": "I cannot confidently resolve this — escalating to human support.",
            "handoff_summary": generate_handoff_summary(user_query, persona, context_chunks)
        }

    # Persona-specific instruction
    if persona == "Technical Expert":
        persona_instructions = "Provide exact technical steps, code and config references."
    elif persona == "Frustrated User":
        persona_instructions = "Empathize, then give short actionable steps in bullets."
    else:
        persona_instructions = "Summarize business impact and timeline briefly."

    context_text = "\n\n".join([f"Source [{c.get('source')}]: {c.get('text')}" for c in context_chunks])

    system_prompt = (
        f"{persona_instructions}\n\nCRITICAL: Base your answer ONLY on the provided context.\n\n{context_text}"
    )

    if genai and os.environ.get("GEMINI_API_KEY"):
        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        resp = client.models.generate_content(
            model=os.getenv("GENERATOR_MODEL", config.GENERATOR_MODEL),
            contents=user_query,
            config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=0.2)
        )
        return {"escalated": False, "response": resp.text, "handoff_summary": None}

    # Fallback: echo best context + simple template
    reply = f"Based on {context_chunks[0].get('source')}:\n{context_chunks[0].get('text')[:500]}"
    return {"escalated": False, "response": reply, "handoff_summary": None}


if __name__ == "__main__":
    print(generate_adaptive_response("How do I reset my password?", "Frustrated User", [{"source": "password_reset_guide.txt", "text": "Step 1...", "score": 0.9}]))
