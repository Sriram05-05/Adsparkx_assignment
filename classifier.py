import os
import json
from typing import Dict

try:
    import google.generativeai as genai
    from google.generativeai import types
except Exception:
    genai = None

SYSTEM_INSTRUCTION = (
    "You are an advanced classification engine. Return JSON with persona, confidence, reasoning."
)

def classify_customer_persona(user_message: str) -> Dict:
    """Classify a user message into one of three personas.

    Falls back to simple heuristics if Gemini client isn't available.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if genai and api_key:
        client = genai.Client(api_key=api_key)
        response_schema = {
            "type": "OBJECT",
            "properties": {
                "persona": {"type": "STRING", "enum": ["Technical Expert", "Frustrated User", "Business Executive"]},
                "confidence": {"type": "NUMBER"},
                "reasoning": {"type": "STRING"}
            },
            "required": ["persona", "confidence", "reasoning"]
        }

        resp = client.models.generate_content(
            model=os.getenv("GENERATOR_MODEL", "gemini-2.5-flash-preview-09-2025"),
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=response_schema,
                temperature=0.1
            )
        )
        try:
            return json.loads(resp.text)
        except Exception:
            pass

    # Heuristic fallback
    lower = user_message.lower()
    if any(tok in lower for tok in ["api", "endpoint", "http", "403", "500", "stacktrace", "curl"]):
        persona = "Technical Expert"
        confidence = 0.6
        reasoning = "Detected technical keywords"
    elif any(tok in lower for tok in ["refund", "charge", "billing", "invoice"]):
        persona = "Frustrated User"
        confidence = 0.7
        reasoning = "Billing-related language"
    elif any(tok in lower for tok in ["uptime", "sla", "timeline", "impact"]):
        persona = "Business Executive"
        confidence = 0.6
        reasoning = "Business-impact keywords"
    else:
        persona = "Frustrated User"
        confidence = 0.5
        reasoning = "Defaulting to empathetic flow"

    return {"persona": persona, "confidence": confidence, "reasoning": reasoning}

if __name__ == "__main__":
    sample = "Our production API key stopped working with a 401 Unauthorized block. Check our logs immediately."
    print(json.dumps(classify_customer_persona(sample), indent=2))
