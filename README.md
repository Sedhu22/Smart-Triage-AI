TRACK_ID=PS01

# Smart Triage AI – Patient Intake Assistant

> **Track:** PS01 (Healthcare – Triage Assistant)  
> **Backend:** Python (Flask + Google Generative AI / Gemini)  
> **Runtime URL:** [http://localhost:8000](http://localhost:8000)  
> **Launch Command:** `python app.py`  

---

## 1. Project Overview

Patients describe symptoms in unstructured everyday conversational language. Emergency and ambulatory clinical staff face heavy intake volumes, requiring rapid, error-free triage sorting to identify life-threatening cases without delaying care.

**Smart Triage AI** takes patient symptom descriptions, dynamically identifies missing clinical variables to ask targeted follow-up questions, applies deterministic clinical safety rules, and generates a structured triage result with urgency and routing—while adhering to strict medical safety guardrails.

### Key Features
- **Rule-Based Triage**: Deterministic ESI clinical rules for chest pain, respiratory distress, fever, abdominal pain, and trauma.
- **Context-Aware Follow-Up Questions**: Generates 2–3 targeted inquiries to clarify symptom duration, severity (1–10), and red flags.
- **Strict No-Guessing Policy**: Never assumes missing variables; unstated parameters are explicitly tracked under `unknown`.
- **Hard Escalation Logic**: Automatically routes high-urgency and clinically uncertain cases to `"Escalate to human"`.
- **Resilient Fallback Simulator**: Executes deterministically out of the box even without external API credentials.

### Strict Safety & Guardrail Principles
- **DO NOT Diagnose Disease**: Categorizes triage urgency (`LOW`, `MEDIUM`, `HIGH`) and department routing (`General`, `Emergency`) without diagnostic claims.
- **Explain Reasoning Clearly**: Every decision cites the specific rule triggered (e.g. `Rule 1`, `Rule 2`, `Rule 3`).
- **Mandatory Escalation for High-Risk & Uncertainty**: Any high urgency, missing critical context, or uncertain presentation mandates `"action": "Escalate to human"`.
- **Strict No-Guessing Policy**: Missing parameters (duration, age, medical history, vitals) are never hallucinated or assumed; they are explicitly tracked under `"unknown"`.
- **Deterministic Safety Override**: Rule-based clinical guardrails have authoritative override over any GenAI output.

---

## 2. Quick Start (Runs in Seconds)

### Requirements
- Python 3.9+ installed.

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Set Gemini API Key
To enable live GenAI reasoning via Gemini 1.5 Flash:
```bash
# Windows PowerShell
$env:GEMINI_API_KEY="your-gemini-api-key"

# Linux / macOS
export GEMINI_API_KEY="your-gemini-api-key"
```
*(Note: If no API key is provided, the application runs seamlessly out of the box using its built-in **Deterministic Clinical Fallback Simulator**.)*

### 3. Launch the Application
```bash
python app.py
```
Open your browser and navigate to: **[http://localhost:8000](http://localhost:8000)**

---

## 3. Strict Clinical Triage Rules

The system implements explicit clinical decision rules with human-readable explanations:

| Rule | Trigger Criteria | Urgency | Department | Explanation | Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rule 1** | Chest pain + sweating (or radiating pain) | **HIGH** | **Emergency** | `Chest pain + sweating indicates cardiac risk (Rule 1)` | `Escalate to human` |
| **Rule 2** | Breathing difficulty / Shortness of breath | **HIGH** | **Emergency** | `Breathing difficulty indicates acute respiratory distress (Rule 2)` | `Escalate to human` |
| **Rule 3** | Mild fever without red flags | **LOW** | **General** | `Mild fever without red flags indicates non-emergency viral presentation (Rule 3)` | `Route to General Clinic` |
| **Rule 3B**| Fever + stiff neck / neuro signs | **HIGH** | **Emergency** | `High fever + stiff neck indicates central nervous system infection risk (Rule 3)` | `Escalate to human` |
| **Rule 4** | Severe abdominal pain / GI bleeding | **HIGH** | **Emergency** | `Severe sudden abdominal pain indicates acute surgical abdomen (Rule 4)` | `Escalate to human` |
| **Rule 5** | Major trauma / Loss of consciousness | **HIGH** | **Emergency** | `Major trauma with loss of consciousness indicates emergency injury risk (Rule 5)` | `Escalate to human` |
| **Rule 6** | Mild runny nose / sore throat | **LOW** | **General** | `Mild upper respiratory symptoms without respiratory distress (Rule 6)` | `Route to General Clinic` |
| **Rule 7** | Uncertain or incomplete presentation | **MEDIUM**| **General** | `Atypical symptom presentation with incomplete clinical context (Rule 7)` | `Escalate to human` |

---

## 4. Structured Output Format

Every triage assessment strictly returns the standardized JSON schema:

```json
{
  "urgency": "LOW | MEDIUM | HIGH",
  "department": "General | Emergency",
  "reason": "Clear rule-based reasoning (must mention rule)",
  "patient_reported": "Original symptoms",
  "follow_up_findings": "Extracted answers",
  "unknown": "Missing info (must NOT guess)",
  "action": "Escalate to human if uncertain or high-risk"
}
```

---

## 5. Demo Instructions & Test Cases

Follow these quick steps to evaluate the assistant in a live demo:

1. Launch the server (`python app.py`) and open **[http://localhost:8000](http://localhost:8000)** in your browser.
2. Test the two benchmark clinical cases:

### Test Case 1: "fever" (Mild / General Clinic Routing)
- **Input:** Enter `"fever"` into the symptom input box and click **Quick Triage**.
- **Expected Result:**
  - **Urgency:** `LOW`
  - **Department:** `General`
  - **Reason:** `Rule 3: Mild fever without red flags indicates non-emergency viral presentation`
  - **Confidence:** `HIGH`
  - **Action:** `General routing`
- **Output:**
```json
{
  "urgency": "LOW",
  "department": "General",
  "reason": "Rule 3: Mild fever without red flags indicates non-emergency viral presentation",
  "patient_reported": "fever",
  "follow_up_findings": "No follow-up answers provided",
  "unknown": "duration unknown, age unknown, history unknown, severity unknown, vitals unknown",
  "action": "General routing",
  "confidence": "HIGH"
}
```

### Test Case 2: "chest pain and sweating" (Cardiac Red Flag / Immediate Emergency Escalation)
- **Input:** Enter `"I have chest pain and sweating"` and click **Begin Intake & Ask Follow-Ups**.
- **Follow-up Interaction:** Answer the generated clinical inquiries (e.g. Duration: `30 minutes`, Radiation: `Left arm`) and click **Complete Triage Assessment**.
- **Expected Result:**
  - **Urgency:** `HIGH`
  - **Department:** `Emergency`
  - **Reason:** `Rule 1: Chest pain + sweating indicates cardiac risk`
  - **Confidence:** `HIGH`
  - **Action:** `Escalate to human`
- **Output:**
```json
{
  "urgency": "HIGH",
  "department": "Emergency",
  "reason": "Rule 1: Chest pain + sweating indicates cardiac risk",
  "patient_reported": "I have chest pain and sweating",
  "follow_up_findings": {
    "duration": "30 minutes",
    "radiation": "Left arm"
  },
  "unknown": "age unknown, history unknown, severity unknown, vitals unknown",
  "action": "Escalate to human",
  "confidence": "HIGH"
}
```

---

## 6. Architecture & Code Modularity

- `app.py`: Main Flask application running on `http://localhost:8000`. Clean error handling, input validation, and API routing.
- `triage_engine.py`: Isolated rule-based clinical engine enforcing Rules 1-7, extracting symptoms, identifying missing variables, and mandating human escalation.
- `gemini_service.py`: Isolated GenAI layer using Gemini 1.5 Flash prompts for targeted follow-up question generation and non-diagnostic reasoning synthesis, with a deterministic fallback simulator for offline execution.
- `templates/index.html`: Responsive clinical dashboard with 1-click hackathon test presets, follow-up inquiry flow, and structured triage output cards.

---

## 7. Medical Disclaimer
*Smart Triage AI is an intake risk prioritization assistant and NOT a medical diagnostic device. It does not diagnose diseases or prescribe treatment. All urgent and uncertain cases are escalated to human medical staff.*
