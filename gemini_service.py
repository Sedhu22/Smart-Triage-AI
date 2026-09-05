"""
Smart Triage AI - GenAI Service (Gemini Integration & Fallback Simulator)
TRACK_ID: PS01 (Healthcare - Triage Assistant)

Separates LLM logic from rule-based clinical logic.
Uses Gemini API with prompt engineering to:
  1. Generate context-aware clinical follow-up questions
  2. Explain clinical triage reasoning in plain, compassionate language
Strict medical guardrails:
  - DO NOT diagnose diseases
  - MUST explain reasoning clearly (mention rule)
  - MUST escalate uncertain cases or high-risk cases ("action": "Escalate to human")
  - MUST NOT guess missing info (explicitly track under "unknown")
  - Graceful fallback to deterministic clinical simulator if API key is not present or API fails
"""

import os
import json
import logging
import warnings
from typing import Dict, List, Any, Optional

warnings.filterwarnings("ignore", category=FutureWarning)

logger = logging.getLogger("SmartTriage.GeminiService")

# Prompt Templates
FOLLOW_UP_PROMPT_TEMPLATE = """You are an expert Clinical Intake & Triage Assistant for emergency and ambulatory intake.
A patient has provided the following unstructured symptom description:

Patient Statement: "{symptoms}"
Detected Symptoms: {detected_symptoms}
Missing Context Variables: {missing_info}

STRICT CLINICAL RULES:
1. DO NOT diagnose any specific disease or medical condition.
2. Formulate 2 to 3 targeted clinical follow-up questions to assess urgency and red flags (e.g., duration of symptoms, age, severity level 1-10, breathing distress, radiation).
3. Questions must be compassionate, clear, and easy for a layperson to answer.
4. MUST NOT guess or assume missing information.

Respond ONLY with valid JSON in the following format:
[
  {{
    "id": "question_1",
    "question": "Question text here?",
    "reason": "Why this question is clinically critical for triage",
    "type": "text" or "select",
    "options": ["Option A", "Option B", "Option C"] (only if type is select)
  }}
]
"""

REASONING_PROMPT_TEMPLATE = """You are an expert Clinical Intake & Triage Assistant for emergency triage.
Synthesize the clinical triage reasoning based strictly on the authoritative triage rule result.

Patient Reported Input: "{symptoms}"
Follow-up Answers: {follow_up_answers}
Triggered Rule: {triggered_rule}
Assigned Urgency: {urgency}
Assigned Department: {department}
Deterministic Clinical Rule Justification: {rule_reasoning}
Identified Missing / Unknown Information: {unknown_info}
Recommended Action: {final_action}

STRICT CLINICAL RULES:
1. DO NOT diagnose any disease. State urgency and triage classification only.
2. Clearly explain why the rule triggered based on patient symptoms (e.g., "Chest pain + sweating indicates cardiac risk (Rule 1)").
3. Explicitly state what information remains unknown or missing (MUST NOT guess).
4. If urgency is HIGH or presentation is uncertain, action MUST be "Escalate to human".

Respond ONLY with valid JSON in this exact structure:
{{
  "urgency": "{urgency}",
  "department": "{department}",
  "reason": "{rule_reasoning}",
  "patient_reported": "{symptoms}",
  "follow_up_findings": "Summary of follow-up answers or 'duration unknown'",
  "unknown": "List of missing info such as age, history, vitals",
  "action": "{final_action}"
}}
"""


class GeminiTriageService:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        self._client_initialized = False
        self._model = None
        self._init_client()

    def _init_client(self):
        if not self.api_key:
            logger.info("No GEMINI_API_KEY detected. Fallback simulator will be active.")
            self._client_initialized = False
            return

        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self._model = genai.GenerativeModel("gemini-1.5-flash")
            self._client_initialized = True
            logger.info("Gemini 1.5 Flash initialized successfully.")
        except Exception as e:
            logger.warning(f"Failed to initialize Gemini client: {e}. Falling back to simulator.")
            self._client_initialized = False

    def is_live(self) -> bool:
        return self._client_initialized and self._model is not None

    def get_mode_label(self) -> str:
        return "Gemini 1.5 Flash (Live GenAI)" if self.is_live() else "Deterministic Clinical Simulator (Offline Fallback)"

    def generate_follow_up_questions(
        self,
        symptoms: str,
        detected_symptoms: List[str],
        missing_info: List[str],
        fallback_questions: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Generates 2-3 intelligent clinical follow-up questions using Gemini API,
        or falls back to the deterministic clinical question generator.
        """
        if not self.is_live():
            return {
                "source": self.get_mode_label(),
                "questions": fallback_questions
            }

        prompt = FOLLOW_UP_PROMPT_TEMPLATE.format(
            symptoms=symptoms,
            detected_symptoms=json.dumps(detected_symptoms),
            missing_info=json.dumps(missing_info)
        )

        try:
            response = self._model.generate_content(
                prompt,
                generation_config={"temperature": 0.2, "response_mime_type": "application/json"}
            )
            raw_text = response.text.strip()
            if raw_text.startswith("```json"):
                raw_text = raw_text[7:]
            if raw_text.startswith("```"):
                raw_text = raw_text[3:]
            if raw_text.endswith("```"):
                raw_text = raw_text[:-3]

            questions = json.loads(raw_text.strip())
            if isinstance(questions, list) and len(questions) > 0:
                return {
                    "source": self.get_mode_label(),
                    "questions": questions[:3]
                }
        except Exception as e:
            logger.warning(f"Gemini follow-up generation failed ({e}). Using clinical fallback.")

        return {
            "source": self.get_mode_label() + " (Fallback activated)",
            "questions": fallback_questions
        }

    def explain_reasoning(
        self,
        symptoms: str,
        follow_up_answers: Dict[str, Any],
        triage_assessment: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Synthesizes structured triage reasoning and clinical explanation.
        The deterministic rule engine results are authoritative, ensuring safety.
        Returns the exact hackathon output schema:
        {
          "urgency": "LOW | MEDIUM | HIGH",
          "department": "General | Emergency",
          "reason": "Clear rule-based reasoning (must mention rule)",
          "patient_reported": "Original symptoms",
          "follow_up_findings": "Extracted answers",
          "unknown": "Missing info (must NOT guess)",
          "action": "Escalate to human if uncertain or high-risk"
        }
        """
        if not self.is_live():
            return self._simulate_reasoning(symptoms, follow_up_answers, triage_assessment)

        prompt = REASONING_PROMPT_TEMPLATE.format(
            symptoms=symptoms,
            follow_up_answers=json.dumps(follow_up_answers),
            triggered_rule=triage_assessment.get("triggered_rule", "Rule 1"),
            urgency=triage_assessment.get("urgency", "MEDIUM"),
            department=triage_assessment.get("department", "General"),
            rule_reasoning=triage_assessment.get("reason", triage_assessment.get("reasoning", "")),
            unknown_info=triage_assessment.get("unknown", ""),
            final_action=triage_assessment.get("action", triage_assessment.get("final_action", ""))
        )

        try:
            response = self._model.generate_content(
                prompt,
                generation_config={"temperature": 0.2, "response_mime_type": "application/json"}
            )
            raw_text = response.text.strip()
            if raw_text.startswith("```json"):
                raw_text = raw_text[7:]
            if raw_text.startswith("```"):
                raw_text = raw_text[3:]
            if raw_text.endswith("```"):
                raw_text = raw_text[:-3]

            data = json.loads(raw_text.strip())

            # Enforce safety guardrail overrides from deterministic rule engine
            data["urgency"] = triage_assessment["urgency"]
            data["department"] = triage_assessment["department"]
            data["reason"] = triage_assessment.get("reason", data.get("reason", ""))
            data["patient_reported"] = triage_assessment.get("patient_reported", data.get("patient_reported", symptoms))
            data["follow_up_findings"] = triage_assessment.get("follow_up_findings", data.get("follow_up_findings", "duration unknown"))
            data["unknown"] = triage_assessment.get("unknown", data.get("unknown", "age unknown, history unknown"))
            data["action"] = triage_assessment.get("action", data.get("action", "Escalate to human"))

            # Aliases for UI backward compatibility
            data["reasoning"] = data["reason"]
            data["final_action"] = data["action"]
            data["patient_reported_symptoms"] = triage_assessment.get("patient_reported_symptoms", [])
            data["unknown_info"] = triage_assessment.get("unknown_info", [])
            data["triggered_rule"] = triage_assessment.get("triggered_rule", "Rule 1")
            data["is_escalated"] = triage_assessment.get("is_escalated", False)
            data["ai_mode"] = self.get_mode_label()
            data["disclaimer"] = triage_assessment.get("disclaimer")

            return data
        except Exception as e:
            logger.warning(f"Gemini reasoning generation failed ({e}). Falling back to simulation.")

        return self._simulate_reasoning(symptoms, follow_up_answers, triage_assessment)

    def _simulate_reasoning(
        self,
        symptoms: str,
        follow_up_answers: Dict[str, Any],
        triage_assessment: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Deterministic reasoning synthesis matching the exact required schema."""
        urgency = triage_assessment["urgency"]
        department = triage_assessment["department"]
        reason = triage_assessment.get("reason", triage_assessment.get("reasoning", ""))
        patient_reported = triage_assessment.get("patient_reported", symptoms)
        follow_up_findings = triage_assessment.get("follow_up_findings", "duration unknown")
        unknown = triage_assessment.get("unknown", "age unknown, history unknown")
        action = triage_assessment.get("action", triage_assessment.get("final_action", "Escalate to human"))

        return {
            "urgency": urgency,
            "department": department,
            "reason": reason,
            "patient_reported": patient_reported,
            "follow_up_findings": follow_up_findings,
            "unknown": unknown,
            "action": action,

            # Compatibility aliases
            "reasoning": reason,
            "final_action": action,
            "patient_reported_symptoms": triage_assessment.get("patient_reported_symptoms", []),
            "unknown_info": triage_assessment.get("unknown_info", []),
            "triggered_rule": triage_assessment.get("triggered_rule", "Rule 1"),
            "is_escalated": triage_assessment.get("is_escalated", False),
            "ai_mode": "Deterministic Clinical Fallback Simulator",
            "disclaimer": triage_assessment.get("disclaimer")
        }


# Global singleton instance
gemini_service = GeminiTriageService()
