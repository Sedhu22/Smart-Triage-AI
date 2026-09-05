"""
Smart Triage AI - Clinical Triage Engine
TRACK_ID: PS01 (Healthcare - Triage Assistant)

Deterministic Clinical Safety Rule Engine implementing Emergency Severity Index (ESI) principles.

Strict Rules Applied:
  Rule 1: Chest pain + sweating → HIGH → Emergency
  Rule 2: Breathing difficulty → HIGH → Emergency
  Rule 3: Mild fever → LOW → General
  Rule 4: Abdominal pain → HIGH / Emergency (if severe/bleeding) or MEDIUM / General
  Rule 5: Injury / Trauma → HIGH / Emergency (major) or MEDIUM / General (sprain)
  Rule 6: Mild upper respiratory → LOW → General
  Rule 7: Uncertain presentation → Escalate to human

Strict Guardrails:
  1. DO NOT diagnose disease
  2. MUST explain reasoning clearly (must mention rule)
  3. MUST escalate uncertain cases or high-risk cases ("action": "Escalate to human")
  4. MUST NOT guess missing info (all missing parameters tracked under "unknown")
"""

import re
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field


@dataclass
class TriageAssessment:
    urgency: str  # "LOW" | "MEDIUM" | "HIGH"
    department: str  # "General" | "Emergency"
    reason: str  # Clear rule-based reasoning (e.g. "Chest pain + sweating indicates cardiac risk (Rule 1)")
    patient_reported: str  # Original symptoms (e.g. "chest pain, sweating")
    follow_up_findings: str  # Extracted answers (e.g. "duration: 30 mins" or "duration unknown")
    unknown: str  # Missing info without guessing (e.g. "age, history, vitals")
    action: str  # "Escalate to human" if high-risk or uncertain
    triggered_rule: str = "Rule 1"
    is_escalated: bool = False
    is_uncertain: bool = False
    missing_info: str = ""
    disclaimer: str = (
        "Strict Clinical Notice: This is a triage priority assessment and NOT a medical diagnosis. "
        "It determines urgency and routing only. Patients experiencing severe symptoms should immediately contact emergency services."
    )

    def __post_init__(self):
        if not self.missing_info:
            self.missing_info = self.unknown if self.unknown and self.unknown != "none" else "Information incomplete"

    def to_dict(self) -> Dict[str, Any]:
        """
        Output dictionary matching EXACT required hackathon JSON schema:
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
        unknown_list = [u.strip() for u in self.unknown.split(",") if u.strip()]
        symptoms_list = [s.strip() for s in self.patient_reported.split(",") if s.strip()]

        return {
            # Required exact schema keys
            "urgency": self.urgency,
            "department": self.department,
            "reason": self.reason,
            "patient_reported": self.patient_reported,
            "follow_up_findings": self.follow_up_findings,
            "unknown": self.unknown,
            "action": self.action,

            # Aliases & rich metadata for web UI and backward compatibility
            "reasoning": self.reason,
            "final_action": self.action,
            "patient_reported_symptoms": symptoms_list,
            "unknown_info": unknown_list,
            "triggered_rule": self.triggered_rule,
            "is_escalated": self.is_escalated,
            "disclaimer": self.disclaimer
        }


class ClinicalTriageEngine:
    """
    Expert rule-based triage engine applying rigorous clinical decision trees.
    Provides authoritative safety guardrails over any LLM prediction.
    """

    def extract_symptoms(self, text: str) -> List[str]:
        """Extract recognizable clinical symptom tokens from plain patient text."""
        cleaned = text.lower()
        found = []

        keywords_map = {
            "chest pain": ["chest pain", "pain in chest", "chest hurts", "chest tightness", "chest pressure", "crushing chest"],
            "sweating": ["sweating", "cold sweat", "sweat", "perspiring", "diaphoresis"],
            "radiating pain": ["radiating", "left arm", "jaw pain", "shoulder pain"],
            "breathing difficulty": ["shortness of breath", "can't breathe", "cannot breathe", "breathing difficulty", "breathless", "hard to breathe", "gasping", "wheezing"],
            "fever": ["fever", "temperature", "chills", "feeling hot", "feverish"],
            "stiff neck": ["stiff neck", "neck stiffness", "rigid neck"],
            "headache": ["headache", "head throbbing", "migraine"],
            "sore throat": ["sore throat", "throat pain", "scratchy throat"],
            "runny nose": ["runny nose", "congestion", "sneezing", "stuffy nose", "cold"],
            "abdominal pain": ["abdominal pain", "stomach pain", "belly ache", "cramps in stomach"],
            "nausea / vomiting": ["nausea", "vomiting", "throwing up", "puking"],
            "dizziness": ["dizzy", "dizziness", "lightheaded", "feeling faint"],
            "injury / trauma": ["twisted ankle", "sprain", "injury", "fell down", "fall", "cut", "bruise", "swelling"],
            "bleeding": ["bleeding", "blood", "vomiting blood", "black stool"],
            "palpitations": ["palpitations", "racing heart", "heart pounding"]
        }

        for label, synonyms in keywords_map.items():
            if any(syn in cleaned for syn in synonyms):
                found.append(label)

        if not found:
            words = [w.strip() for w in re.split(r'[,.\n;]+', text) if len(w.strip()) > 2]
            found = words[:3] if words else ["unspecified symptoms"]

        return found

    def detect_missing_info(self, text: str, answers: Optional[Dict[str, Any]] = None) -> List[str]:
        """
        Identify crucial clinical variables that are unknown/missing.
        Strict rule: MUST NOT guess missing info.
        """
        answers = answers or {}
        combined = (text + " " + " ".join(str(v) for v in answers.values())).lower()
        missing = []

        # 1. Duration / Onset
        has_duration = any(k in combined for k in [
            "minute", "hour", "day", "week", "yesterday", "since", "ago", "started", "sudden", "gradual"
        ])
        if not has_duration and "duration" not in answers:
            missing.append("duration unknown")

        # 2. Patient Age
        has_age = bool(re.search(r'\b\d{1,2}\s*(years old|yo|yr|m|month)\b', combined)) or "age" in combined
        if not has_age and "age" not in answers:
            missing.append("age unknown")

        # 3. Medical History
        has_history = any(k in combined for k in [
            "history of", "diagnosed with", "hypertension", "diabetic", "asthma", "heart disease",
            "smoker", "no prior history", "healthy", "none"
        ])
        if not has_history and "medical_history" not in answers:
            missing.append("history unknown")

        # 4. Severity Rating
        has_severity = bool(re.search(r'\b([1-9]|10)\s*(/|out of)?\s*10\b', combined)) or any(
            k in combined for k in ["mild", "moderate", "severe", "extreme", "bearable", "excruciating"]
        )
        if not has_severity and "severity" not in answers:
            missing.append("severity unknown")

        # 5. Objective Vital Signs
        has_vitals = any(k in combined for k in ["bp", "blood pressure", "spo2", "pulse", "bpm", "oxygen", "temp", "degrees"])
        if not has_vitals:
            missing.append("vitals unknown")

        return missing

    def determine_follow_up_questions(self, initial_text: str, detected_symptoms: List[str]) -> List[Dict[str, Any]]:
        """
        Generate targeted clinical follow-up questions tailored to missing critical info.
        """
        text = initial_text.lower()
        questions = []

        # Category 1: Cardiac / Chest Pain
        if any(w in text for w in ["chest", "heart", "sweat", "arm", "jaw"]):
            questions.append({
                "id": "duration",
                "question": "How long have you had this chest discomfort, and did it start suddenly?",
                "reason": "Duration and onset are vital markers for acute cardiac risk.",
                "type": "text"
            })
            questions.append({
                "id": "radiation",
                "question": "Does the pain radiate to your left arm, jaw, neck, or back?",
                "reason": "Radiation strongly correlates with emergent acute coronary events.",
                "type": "select",
                "options": ["No radiation", "Left arm / shoulder", "Jaw / neck", "Back", "Both arms"]
            })
            questions.append({
                "id": "associated_cardiac",
                "question": "Are you also experiencing shortness of breath, cold sweating, or nausea?",
                "reason": "Autonomic symptoms indicate acute myocardial distress.",
                "type": "select",
                "options": ["Yes, sweating and/or shortness of breath", "Yes, nausea/dizziness", "None of these"]
            })

        # Category 2: Breathing Difficulty
        elif any(w in text for w in ["breathe", "breath", "gasp", "wheez"]):
            questions.append({
                "id": "respiratory_severity",
                "question": "Are you able to speak full sentences without pausing for breath?",
                "reason": "Ability to vocalize continuous sentences measures ventilatory reserve.",
                "type": "select",
                "options": ["Yes, speaking easily", "Can only speak short phrases", "Struggling to speak even single words"]
            })
            questions.append({
                "id": "duration",
                "question": "When did your breathing difficulty begin?",
                "reason": "Differentiates acute airway compromise from subacute conditions.",
                "type": "text"
            })

        # Category 3: Fever
        elif any(w in text for w in ["fever", "temp", "chill", "hot"]):
            questions.append({
                "id": "fever_temperature",
                "question": "What is your measured temperature, and how many days has the fever lasted?",
                "reason": "Temperature magnitude and duration determine infectious risk level.",
                "type": "text"
            })
            questions.append({
                "id": "fever_red_flags",
                "question": "Do you have a stiff neck, light sensitivity, confusion, or a new purple rash?",
                "reason": "These findings indicate neuro-infectious emergencies such as meningitis.",
                "type": "select",
                "options": ["None of these", "Stiff neck / light sensitivity", "Confusion / lethargy", "Purple rash"]
            })

        # Category 4: Abdominal Pain
        elif any(w in text for w in ["stomach", "abdom", "belly", "cramp"]):
            questions.append({
                "id": "abdominal_onset",
                "question": "Did the stomach pain start suddenly, and how severe is it (1-10)?",
                "reason": "Sudden severe pain points toward acute surgical abdomen.",
                "type": "text"
            })
            questions.append({
                "id": "gi_bleeding",
                "question": "Have you vomited blood or noticed dark/black stools?",
                "reason": "GI bleeding requires immediate emergency evaluation.",
                "type": "select",
                "options": ["No bleeding signs", "Vomited blood", "Black stools", "Unsure"]
            })

        # Category 5: Injury / Trauma
        elif any(w in text for w in ["fall", "fell", "hit", "twist", "ankle", "cut", "bleed", "injury"]):
            questions.append({
                "id": "head_trauma",
                "question": "Did the injury involve your head, and did you lose consciousness even briefly?",
                "reason": "Loss of consciousness after head trauma mandates emergency CT.",
                "type": "select",
                "options": ["No head trauma / No loss of consciousness", "Head trauma with brief blackout", "Head trauma without loss of consciousness"]
            })
            questions.append({
                "id": "weight_bearing",
                "question": "Are you able to bear weight or move the injured area?",
                "reason": "Inability to bear weight indicates potential acute fracture.",
                "type": "select",
                "options": ["Can bear weight / normal alignment", "Cannot bear weight", "Visible deformity"]
            })

        # Default clinical questions
        if len(questions) < 2:
            questions.append({
                "id": "duration",
                "question": "How long have you been experiencing these symptoms?",
                "reason": "Symptom duration is a core triage parameter.",
                "type": "text"
            })
            questions.append({
                "id": "severity",
                "question": "On a scale from 1 (very mild) to 10 (worst imaginable), how would you rate your severity?",
                "reason": "Standardized subjective severity assessment.",
                "type": "select",
                "options": ["1-3 (Mild)", "4-6 (Moderate)", "7-10 (Severe)"]
            })

        return questions[:3]

    def evaluate(self, initial_text: str, follow_up_answers: Optional[Dict[str, Any]] = None) -> TriageAssessment:
        """
        Execute deterministic clinical triage evaluation according to exact hackathon rules:
          Rule 1: Chest pain + sweating → HIGH → Emergency
          Rule 2: Breathing difficulty → HIGH → Emergency
          Rule 3: Mild fever → LOW → General
          Rule 4: Abdominal pain → HIGH (severe) or MEDIUM (moderate)
          Rule 5: Injury / Trauma → HIGH (major) or MEDIUM (sprain)
          Rule 6: Mild upper respiratory → LOW → General
          Rule 7: Uncertain presentation → Escalate to human
        """
        follow_up_answers = follow_up_answers or {}
        combined_text = (initial_text + " " + " ".join(str(v) for v in follow_up_answers.values())).lower()

        symptoms_list = self.extract_symptoms(initial_text)
        patient_reported_str = ", ".join(symptoms_list) if symptoms_list else initial_text.strip()

        missing_list = self.detect_missing_info(initial_text, follow_up_answers)
        unknown_str = ", ".join(missing_list) if missing_list else "none"

        # Format follow-up findings string
        if follow_up_answers and any(v for v in follow_up_answers.values()):
            findings_parts = [f"{k}: {v}" for k, v in follow_up_answers.items() if v]
            follow_up_findings_str = ", ".join(findings_parts)
        else:
            follow_up_findings_str = "duration unknown"

        # =========================================================================
        # RULE 1: CHEST PAIN + SWEATING → HIGH → EMERGENCY
        # =========================================================================
        has_chest = any(k in combined_text for k in [
            "chest pain", "chest tightness", "chest pressure", "crushing chest", "heavy chest", "pain in chest"
        ])
        has_sweat = any(k in combined_text for k in [
            "sweat", "sweating", "cold sweat", "diaphoresis", "perspiring"
        ])
        has_radiation = any(k in combined_text for k in [
            "radiat", "left arm", "jaw", "shoulder"
        ])

        if has_chest and (has_sweat or has_radiation):
            return TriageAssessment(
                urgency="HIGH",
                department="Emergency",
                reason="Chest pain + sweating indicates cardiac risk (Rule 1)",
                patient_reported=patient_reported_str,
                follow_up_findings=follow_up_findings_str,
                unknown=unknown_str,
                action="Escalate to human",
                triggered_rule="Rule 1",
                is_escalated=True
            )

        if has_chest:
            return TriageAssessment(
                urgency="HIGH",
                department="Emergency",
                reason="Acute chest pain indicates potential cardiac risk requiring emergency ECG (Rule 1)",
                patient_reported=patient_reported_str,
                follow_up_findings=follow_up_findings_str,
                unknown=unknown_str,
                action="Escalate to human",
                triggered_rule="Rule 1",
                is_escalated=True
            )

        # =========================================================================
        # RULE 2: BREATHING DIFFICULTY → HIGH → EMERGENCY
        # =========================================================================
        has_resp_severe = any(k in combined_text for k in [
            "can't breathe", "cannot breathe", "shortness of breath", "gasping",
            "struggling to breathe", "breathing difficulty", "blue lips", "cyanosis",
            "stridor", "suffocating", "breathless", "struggling to speak"
        ])

        if has_resp_severe:
            return TriageAssessment(
                urgency="HIGH",
                department="Emergency",
                reason="Breathing difficulty indicates acute respiratory distress (Rule 2)",
                patient_reported=patient_reported_str,
                follow_up_findings=follow_up_findings_str,
                unknown=unknown_str,
                action="Escalate to human",
                triggered_rule="Rule 2",
                is_escalated=True
            )

        # =========================================================================
        # RULE 3: FEVER RULES
        # Rule 3A: High fever + red flags (stiff neck, confusion, >103°F) → HIGH → Emergency
        # Rule 3B: Mild fever → LOW → General
        # =========================================================================
        has_fever = any(k in combined_text for k in [
            "fever", "temperature", "chills", "high temp", "101", "102", "103", "104", "feverish"
        ])
        has_fever_red_flag = any(k in combined_text for k in [
            "stiff neck", "neck stiffness", "confusion", "purple rash", "petechiae", "104", "105"
        ])

        if has_fever and has_fever_red_flag:
            return TriageAssessment(
                urgency="HIGH",
                department="Emergency",
                reason="High fever + stiff neck indicates central nervous system infection risk (Rule 3)",
                patient_reported=patient_reported_str,
                follow_up_findings=follow_up_findings_str,
                unknown=unknown_str,
                action="Escalate to human",
                triggered_rule="Rule 3",
                is_escalated=True
            )

        if has_fever:
            # Check if high fever without neurological flags
            if any(k in combined_text for k in ["103", "103.5", "104", "high fever", "39.5", "40"]):
                return TriageAssessment(
                    urgency="MEDIUM",
                    department="General",
                    reason="High temperature (>103°F) without acute neurological signs requires clinic evaluation (Rule 3)",
                    patient_reported=patient_reported_str,
                    follow_up_findings=follow_up_findings_str,
                    unknown=unknown_str,
                    action="Route to General Clinic",
                    triggered_rule="Rule 3",
                    is_escalated=False
                )
            # Default mild fever -> LOW -> General
            return TriageAssessment(
                urgency="LOW",
                department="General",
                reason="Mild fever without red flags indicates non-emergency viral presentation (Rule 3)",
                patient_reported=patient_reported_str,
                follow_up_findings=follow_up_findings_str,
                unknown=unknown_str,
                action="Route to General Clinic",
                triggered_rule="Rule 3",
                is_escalated=False
            )

        # =========================================================================
        # RULE 4: ABDOMINAL PAIN RULES
        # =========================================================================
        has_abdo_severe = any(k in combined_text for k in [
            "severe abdominal", "severe stomach", "sudden abdominal", "vomiting blood",
            "black stool", "tarry stool", "excruciating stomach", "rigid abdomen"
        ])
        has_abdo_moderate = any(k in combined_text for k in [
            "stomach pain", "abdominal pain", "belly ache", "cramp", "nausea", "vomit"
        ])

        if has_abdo_severe:
            return TriageAssessment(
                urgency="HIGH",
                department="Emergency",
                reason="Severe sudden abdominal pain with bleeding/peritoneal signs indicates acute surgical abdomen (Rule 4)",
                patient_reported=patient_reported_str,
                follow_up_findings=follow_up_findings_str,
                unknown=unknown_str,
                action="Escalate to human",
                triggered_rule="Rule 4",
                is_escalated=True
            )

        if has_abdo_moderate:
            return TriageAssessment(
                urgency="MEDIUM",
                department="General",
                reason="Subacute abdominal discomfort without acute surgical signs (Rule 4)",
                patient_reported=patient_reported_str,
                follow_up_findings=follow_up_findings_str,
                unknown=unknown_str,
                action="Route to General Clinic",
                triggered_rule="Rule 4",
                is_escalated=False
            )

        # =========================================================================
        # RULE 5: INJURY & TRAUMA RULES
        # =========================================================================
        has_trauma_severe = any(k in combined_text for k in [
            "head injury", "passed out", "loss of consciousness", "blackout",
            "uncontrolled bleeding", "bone sticking", "deformity", "cannot move limbs"
        ])
        has_trauma_moderate = any(k in combined_text for k in [
            "twisted ankle", "sprain", "swelling", "twisted knee", "limping", "cut", "fell", "bruise", "fall"
        ])

        if has_trauma_severe:
            return TriageAssessment(
                urgency="HIGH",
                department="Emergency",
                reason="Major trauma with loss of consciousness or structural deformity (Rule 5)",
                patient_reported=patient_reported_str,
                follow_up_findings=follow_up_findings_str,
                unknown=unknown_str,
                action="Escalate to human",
                triggered_rule="Rule 5",
                is_escalated=True
            )

        if has_trauma_moderate:
            return TriageAssessment(
                urgency="MEDIUM",
                department="General",
                reason="Isolated musculoskeletal injury with preserved weight-bearing (Rule 5)",
                patient_reported=patient_reported_str,
                follow_up_findings=follow_up_findings_str,
                unknown=unknown_str,
                action="Route to General Clinic",
                triggered_rule="Rule 5",
                is_escalated=False
            )

        # =========================================================================
        # RULE 6: MILD UPPER RESPIRATORY / BENIGN (LOW / GENERAL)
        # =========================================================================
        has_resp_mild = any(k in combined_text for k in [
            "mild cough", "cough", "runny nose", "sneezing", "congestion",
            "sore throat", "scratchy throat", "mild cold", "sniffles"
        ])

        if has_resp_mild:
            return TriageAssessment(
                urgency="LOW",
                department="General",
                reason="Mild upper respiratory symptoms without respiratory distress (Rule 6)",
                patient_reported=patient_reported_str,
                follow_up_findings=follow_up_findings_str,
                unknown=unknown_str,
                action="Route to General Clinic",
                triggered_rule="Rule 6",
                is_escalated=False
            )

        # =========================================================================
        # RULE 7: UNCERTAIN / INSUFFICIENT INFORMATION (MANDATORY ESCALATION)
        # =========================================================================
        return TriageAssessment(
            urgency="MEDIUM",
            department="General",
            reason="Atypical symptom presentation with incomplete clinical context (Rule 7)",
            patient_reported=patient_reported_str,
            follow_up_findings=follow_up_findings_str,
            unknown=unknown_str,
            action="Escalate to human",
            triggered_rule="Rule 7",
            is_escalated=True,
            is_uncertain=True
        )


# Global singleton instance
triage_engine = ClinicalTriageEngine()
