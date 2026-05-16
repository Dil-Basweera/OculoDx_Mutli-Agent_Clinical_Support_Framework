# 👁️ OculoDx: A Multi-Agent Clinical Support Framework for OCT Based Retinal Disease Analysis.

An end-to-end **Agentic AI pipeline for retinal disease diagnosis and medical report generation using** **SwinV2, Explainable AI (XAI), and multi-agent LLM orchestration (LangGraph)**.

This system combines **computer vision, interpretability, and clinical reasoning agents** to generate reliable, explainable, and human-reviewable medical reports.



## Key Highlights

-  **SwinV2 Transformer** for retinal OCT classification  
-  **Explainable AI (XAI):**
  - Attention Rollout (primary)
  - GradCAM++ (fallback for specific classes)
-  **Multi-Agent LLM System (LangGraph):**
  - Retina Specialist
  - Ocular Imaging Specialist (Vision-enabled)
  - Preliminary Report Generator (for Clinician review)
  - Director Agent (final report synthesis)
-  **Human-in-the-Loop Review**
-  **Confidence-based Diagnosis + Differential Ranking**
-  **3-Panel Visualization:** Original | Attention Map | Overlay  
-  **Streamlit UI (OculoDx)** for interactive analysis  
-  **Automated PDF Report Generation**

---

##  System Architecture
```text
 START
    ├─► SwinV2_Classifier
    └─► XAI_Generator  (Attention Rollout)
          └────────┬──────────┘
                   ▼
            Shared_Prompt
                   │
          ┌────────┴────────┐
          ▼                 ▼
  Retina_Specialist   Ocular_Imaging_Specialist
          └────────┬────────┘
                   ▼
         Preliminary_Report  (8B fast draft for doctor)
                   ▼
          Clinician_Review ← INTERRUPT
                   ▼
           Director_Agent  (70B final report)
                   ▼
                  END
```



##  Core Components

### 🔹 1. SwinV2 Classifier
- Transformer-based vision model for OCT classification  
- Outputs probability distribution across:
  - AMD, CNV, CSR, DME, DR, DRUSEN, MH, NORMAL  



### 🔹 2. Explainable AI (XAI)

| Method              | Usage |
|--------------------|------|
| Attention Rollout  | Primary method (most classes) |
| GradCAM++          | Used for CNV, DRUSEN |

- Produces **attention heatmaps**
- Ensures **clinical interpretability**
- Generates:
  - Raw heatmap
  - Overlay visualization
  - 3-panel diagnostic view



### 🔹 3. Multi-Agent LLM System (LangGraph)

####  Retina Specialist
- Clinical reasoning using OCT features  
- Disease progression + differential diagnosis  

####  Ocular Imaging Specialist
- Vision-enabled LLM  
- Uses:
  - Heatmap
  - OCT anatomy reference  
- Identifies **retinal layers + pathology alignment**

####  Director Agent
- Uses **70B LLM**
- Produces final structured medical report  
- Incorporates clinician feedback  



### 🔹 4. Human-in-the-Loop (HITL)
- Clinician reviews preliminary report  
- Can:
  - Approve
  - Modify
  - Add recommendations  



### 🔹 5. Streamlit UI (OculoDx)

- Upload OCT scan  
- View:
  - Diagnosis + confidence  
  - XAI visualization  
  - Generated report  
- Provide clinician feedback  
- Download PDF report  



## 🗂️ Project Structure
```text
OculoDx/
│── assets/ # Reference images (OCT anatomy)
│── models/ # Trained SwinV2 model
│── output/ # Generated images
│── results/ # Intermediate outputs
│── app.py # Streamlit UI
│── main.py # LangGraph pipeline
│── gradcampp.py # GradCAM++ implementation
│── attentionrollout.py # Attention Rollout
│── report_pdf.py # PDF generation
│── verify.py # Validation utilities
│── state.py # Graph state schema
│── requirements.txt
└──.env
```

## Screenshots

### Home Page
<p align="center">
  <img src="screenshots/Ui0.png" width="48%">
  <img src="screenshots/Ui1.png" width="48%">
</p>

### Preliminary Report and Final Report
<p align="center">
  <img src="screenshots/Ui2.png" width="48%">
  <img src="screenshots/Ui3.png" width="48%">
</p>

### Downloaded Report PDF
<p align="center">
  <img src="screenshots/report1.png" width="48%">
  <img src="screenshots/report2.png" width="48%">
</p>