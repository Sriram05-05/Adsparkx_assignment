from typing import List, Dict
import json

def generate_handoff_summary(user_query: str, persona: str, context_chunks: List[Dict]) -> str:
    handoff = {
        "persona": persona,
        "detected_issue": (user_query[:200] + "...") if len(user_query) > 200 else user_query,
        "retrieved_sources": [c.get("source") for c in context_chunks],
        "confidence_score": max([c.get("score", 0.0) for c in context_chunks]) if context_chunks else 0.0,
        "recommended_action": "Review logs, verify user account, escalate to billing if needed."
    }
    return json.dumps(handoff, indent=2)
