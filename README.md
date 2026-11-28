# 🩺 Dr. House — Clinical Root-Cause Diagnostics Engine

**Hackathon 2026 | Challenge #2: Dr. House**

## 🎯 Overview
In complex clinical cases, surface-level symptoms often point to an obvious—yet wrong—diagnosis. **Dr. House** is a multi-agent diagnostic prototype that correlates seemingly unrelated patient data (vitals, lab results, pharmacy prescriptions, and clinical notes) to reject cognitive biases and uncover the true hidden root cause.

## 🧠 How It Works (4 Core Pillars)
1. **Multi-Source Data Correlation:** Aligns and merges heterogeneous patient timelines (`vitals.csv`, `lab_results.json`, `pharmacy_records.csv`, `doctor_notes.txt`).
2. **Anti-Bias Hypothesis Engine:** Uses a multi-step reasoning pipeline where a *Skeptic Agent* actively searches for contradictions in the initial "obvious" diagnosis before synthesizing alternative hypotheses.
3. **Signal vs. Noise Filtering:** Statistical anomaly detection filters out clinical red herrings and incomplete records before LLM reasoning.
4. **Explainable Evidence Trail:** Outputs a transparent step-by-step chain of evidence linking specific timestamps and records to the final verdict.

## 🏗️ Architecture & Tech Stack
* **Data & Correlation Engine:** Python, Pandas, SciPy
* **AI Reasoning Core:** Multi-agent LLM pipeline (Primary Diagnostician → Devil's Advocate / Skeptic → Cross-Domain Synthesizer)
* **Backend API:** FastAPI
* **Frontend Dashboard:** Streamlit / React

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/Challenge-2Hack.git
cd Challenge-2Hack
