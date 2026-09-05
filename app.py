"""
Smart Triage AI – Patient Intake Assistant
TRACK_ID: PS01 (Healthcare – Triage Assistant)

Main Runnable Application.
Launch Command:
    python app.py
Access URL:
    http://localhost:8000
"""

import os
import sys
import logging
from flask import Flask, request, jsonify, render_template

# Load environment variables if .env exists
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from triage_engine import triage_engine
from gemini_service import gemini_service, GeminiTriageService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("SmartTriageApp")

app = Flask(__name__, template_folder="templates")
app.config["JSON_SORT_KEYS"] = False


@app.route("/")
def index():
    """Render the patient intake & triage interface."""
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint providing engine status."""
    return jsonify({
        "status": "healthy",
        "track_id": "PS01",
        "project": "Smart Triage AI – Patient Intake Assistant",
        "ai_mode": gemini_service.get_mode_label(),
        "is_live_gemini": gemini_service.is_live()
    })


@app.route("/api/set-key", methods=["POST"])
def set_api_key():
    """Allow updating the Gemini API key dynamically at runtime."""
    data = request.get_json() or {}
    new_key = data.get("api_key", "").strip()

    global gemini_service
    if new_key:
        os.environ["GEMINI_API_KEY"] = new_key
        gemini_service = GeminiTriageService(api_key=new_key)
        return jsonify({
            "status": "success",
            "message": "Gemini API key configured successfully!",
            "ai_mode": gemini_service.get_mode_label(),
            "is_live": gemini_service.is_live()
        })
    else:
        # Reset to fallback
        gemini_service = GeminiTriageService(api_key="")
        return jsonify({
            "status": "success",
            "message": "Reset to Deterministic Clinical Fallback Simulator mode.",
            "ai_mode": gemini_service.get_mode_label(),
            "is_live": False
        })


@app.route("/api/intake", methods=["POST"])
def intake_symptoms():
    """
    Step 1: Patient symptom ingestion.
    Extracts recognized symptoms, detects missing critical clinical variables,
    and returns targeted follow-up questions.
    """
    try:
        data = request.get_json(silent=True) or {}
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid request body; expected JSON object."}), 400

        symptoms = data.get("symptoms", "")
        if not isinstance(symptoms, str) or not symptoms.strip():
            return jsonify({"error": "Symptom description cannot be empty."}), 400
        symptoms = symptoms.strip()

        client_key = data.get("api_key", "")
        client_key = client_key.strip() if isinstance(client_key, str) else ""

        # Temporary service instance if user passed a one-off key
        active_service = GeminiTriageService(api_key=client_key) if client_key and client_key != gemini_service.api_key else gemini_service

        # 1. Deterministic symptom extraction
        detected_symptoms = triage_engine.extract_symptoms(symptoms)

        # 2. Missing info detection
        missing_info = triage_engine.detect_missing_info(symptoms)

        # 3. Clinical baseline follow-up questions
        baseline_questions = triage_engine.determine_follow_up_questions(symptoms, detected_symptoms)

        # 4. Generate questions via GenAI (or clinical fallback)
        follow_up_data = active_service.generate_follow_up_questions(
            symptoms=symptoms,
            detected_symptoms=detected_symptoms,
            missing_info=missing_info,
            fallback_questions=baseline_questions
        )

        return jsonify({
            "symptoms": symptoms,
            "detected_symptoms": detected_symptoms,
            "missing_info": missing_info,
            "source": follow_up_data.get("source"),
            "questions": follow_up_data.get("questions", [])
        })
    except Exception as e:
        logger.exception("Error processing intake: %s", e)
        return jsonify({"error": "Internal error processing intake", "details": str(e)}), 500


@app.route("/api/triage", methods=["POST"])
def perform_triage():
    """
    Step 2: Complete Triage Assessment.
    Applies deterministic safety rules across Chest Pain, Breathing, Fever, Injury, Abdominal Pain.
    Enforces a strict safe_output wrapper and hard escalation logic:
      - Never returns raw AI output directly
      - High urgency or uncertain presentation forces 'Escalate to human'
      - Missing information is never guessed and tracked under 'unknown'
      - Follow-up findings returns dictionary or 'No follow-up answers provided'
    """
    try:
        data = request.get_json(silent=True) or {}
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid request body; expected JSON object."}), 400

        symptoms = data.get("symptoms", "")
        if not isinstance(symptoms, str) or not symptoms.strip():
            return jsonify({"error": "Symptom description is required."}), 400
        symptoms = symptoms.strip()

        follow_up_answers = data.get("follow_up_answers", {})
        if not isinstance(follow_up_answers, dict):
            follow_up_answers = {}

        # Sanitize follow-up responses by filtering out empty/whitespace values
        clean_answers = {
            str(k): (v.strip() if isinstance(v, str) else v)
            for k, v in follow_up_answers.items()
            if (v is not None and str(v).strip() != "")
        }

        client_key = data.get("api_key", "")
        client_key = client_key.strip() if isinstance(client_key, str) else ""

        # Structured audit log for incoming triage requests
        logger.info("Processing triage request: '%s' (Follow-ups answered: %d)", symptoms[:60], len(clean_answers))

        active_service = GeminiTriageService(api_key=client_key) if client_key and client_key != gemini_service.api_key else gemini_service

        # Pipeline Stage 1: Deterministic Clinical Rule Engine Evaluation (Authoritative Ground Truth)
        assessment = triage_engine.evaluate(
            initial_text=symptoms,
            follow_up_answers=clean_answers
        )

        # Pipeline Stage 2: GenAI Reasoning Synthesis & Plain-Language Explanation
        try:
            final_output = active_service.explain_reasoning(
                symptoms=symptoms,
                follow_up_answers=clean_answers,
                triage_assessment=assessment.to_dict()
            )
            if not isinstance(final_output, dict):
                final_output = {}
        except Exception as ai_err:
            logger.warning("GenAI reasoning failed; falling back to deterministic engine: %s", ai_err)
            final_output = {}

        # Pipeline Stage 3: Hard Escalation Logic (Safety Guardrail)
        # Any HIGH urgency or clinically ambiguous presentation mandates human medical review
        is_high = assessment.urgency == "HIGH"
        is_uncertain = getattr(assessment, "is_uncertain", True)
        force_escalate = is_high or is_uncertain

        # Pipeline Stage 4: Safe Output Wrapper
        # Guarantees rigid JSON response contract and enforces no-guessing policy
        findings = clean_answers if clean_answers else "No follow-up answers provided"

        unknown_val = getattr(assessment, "missing_info", None) or getattr(assessment, "unknown", None)
        if not unknown_val or unknown_val == "none":
            unknown_val = "Information incomplete"

        unknown_list = [
            u.strip()
            for u in str(unknown_val).split(",")
            if u.strip()
        ]

        rule_name = getattr(assessment, "triggered_rule", "Rule 1")
        rule_reason = getattr(assessment, "reason", getattr(assessment, "reasoning", "Clinical safety rule evaluation"))
        raw_reason = final_output.get("reason") or final_output.get("reasoning") or rule_reason
        if rule_name not in raw_reason:
            reason_val = f"{rule_name}: {raw_reason}"
        else:
            reason_val = raw_reason

        # Safety override: emergency department routing is mandatory for high-urgency conditions
        department_val = final_output.get("department", assessment.department)
        if assessment.urgency == "HIGH":
            department_val = "Emergency"

        # Triage certainty level
        confidence_val = "HIGH" if not is_uncertain else "LOW"

        logger.info("Triage result computed: Urgency=%s, Dept=%s, Rule=%s, Escalate=%s",
                    assessment.urgency, department_val, rule_name, force_escalate)

        safe_output = {
            "urgency": assessment.urgency,
            "department": department_val,
            "reason": reason_val,
            "patient_reported": symptoms,
            "follow_up_findings": findings,
            "unknown": unknown_val,
            "action": "Escalate to human" if force_escalate else "General routing",
            "confidence": confidence_val,

            # UI compatibility fields
            "reasoning": reason_val,
            "final_action": "Escalate to human" if force_escalate else "General routing",
            "patient_reported_symptoms": [s.strip() for s in getattr(assessment, "patient_reported", symptoms).split(",") if s.strip()],
            "unknown_info": unknown_list if unknown_list else ["Information incomplete"],
            "triggered_rule": rule_name,
            "is_escalated": force_escalate,
            "is_uncertain": is_uncertain,
            "ai_mode": active_service.get_mode_label(),
            "disclaimer": getattr(assessment, "disclaimer", "Strict Clinical Notice: This is a triage priority assessment and NOT a medical diagnosis.")
        }

        logger.info("Triage completed successfully for: '%s' -> %s / %s", symptoms[:40], assessment.urgency, department_val)
        return jsonify(safe_output)
    except Exception as e:
        logger.exception("Error performing triage: %s", e)
        return jsonify({"error": "Internal error performing triage", "details": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"\n" + "=" * 65)
    print(f"  Smart Triage AI – Patient Intake Assistant")
    print(f"  TRACK_ID: PS01 (Healthcare – Triage Assistant)")
    print(f"  Server running at: http://localhost:{port}")
    print(f"  AI Mode: {gemini_service.get_mode_label()}")
    print("=" * 65 + "\n")
    
    app.run(host="0.0.0.0", port=port, debug=False)
