"""
extractor.py — LLM reads text and extracts entities + relationships as JSON.

Example input:
  "Sarah Chen is the CEO of TechCorp. TechCorp is based in San Francisco."

Example output:
  {
    "entities": [
      {"name": "Sarah Chen", "type": "Person"},
      {"name": "TechCorp",   "type": "Company"},
      {"name": "San Francisco", "type": "Place"}
    ],
    "relationships": [
      {"from": "Sarah Chen",  "relationship": "CEO_OF",      "to": "TechCorp"},
      {"from": "TechCorp",    "relationship": "LOCATED_IN",  "to": "San Francisco"}
    ]
  }
"""

import json
import re
import ollama

GENERATE_MODEL = "llama3.2"


def extract(text: str) -> dict:
    """
    Send text to LLM → get back entities and relationships as JSON.
    """
    prompt = f"""You are an information extraction expert.
Read the text below and extract ALL entities and relationships between them.

Return ONLY a valid JSON object with this exact structure:
{{
  "entities": [
    {{"name": "entity name", "type": "Person|Company|Product|Place|Technology|Event"}}
  ],
  "relationships": [
    {{"from": "entity name", "relationship": "RELATIONSHIP_TYPE", "to": "entity name"}}
  ]
}}

Rules:
- Entity types must be one of: Person, Company, Product, Place, Technology, Event
- Relationship types should be uppercase with underscores e.g. WORKS_AT, REPORTS_TO, LOCATED_IN, FOUNDED_BY, USES, COMPETES_WITH, ACQUIRED, PARTNERED_WITH, LEADS, FUNDED_BY
- Only include entities and relationships clearly stated in the text
- Return ONLY the JSON, nothing else

Text:
{text}

JSON:"""

    print(f"  Extracting entities from {len(text)} chars ...", end=" ", flush=True)

    response = ollama.chat(
        model=GENERATE_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = response["message"]["content"].strip()

    # Strip markdown code blocks if LLM wraps the JSON
    raw = re.sub(r"```json\s*", "", raw)
    raw = re.sub(r"```\s*", "", raw)
    raw = raw.strip()

    try:
        result = json.loads(raw)
        entities      = result.get("entities", [])
        relationships = result.get("relationships", [])
        print(f"✓  {len(entities)} entities, {len(relationships)} relationships")
        return {"entities": entities, "relationships": relationships}
    except json.JSONDecodeError:
        print(f"✗  JSON parse failed")
        return {"entities": [], "relationships": []}
