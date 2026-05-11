import os
import io
import base64
import threading
import timm
import torch
from torchvision import transforms
from PIL import Image
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

from state import AgentState
from attentionrollout import generate_attention_overlay
from gradcampp import generate_gradcampp_overlay

load_dotenv()


# Configuration


MODEL_PATH  = os.getenv("MODEL_PATH", r"models/best_swinv2_oct.pth")
NUM_CLASSES = 8
CLASS_NAMES = ["AMD", "CNV", "CSR", "DME", "DR", "DRUSEN", "MH", "NORMAL"]

# ⚠️  Move your key to .env:  GROQ_API_KEY=gsk_...
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

VISION_TIMEOUT_SEC = 12

# Reference OCT anatomy image — load once at startup for Vision LLM region mapping
# Download a labeled OCT diagram (CC0) and place at assets/oct_anatomy_reference.jpg
REFERENCE_OCT_PATH = os.getenv("REFERENCE_OCT_PATH", "assets/oct_anatomy_reference.jpg")

INFERENCE_TRANSFORMS = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ── Disease-specific anatomy context for Vision LLM ─
# Tells Ocular_Imaging_Specialist how each disease DEFORMS the normal anatomy,
# so it can reconcile the normal reference image against the patient scan.
DISEASE_ANATOMY_CONTEXT = {
    "DME": (
        "ANATOMICAL NOTE — DME: Expect intraretinal cystic spaces (hyporeflective round/oval voids) "
        "expanding the INL, OPL, and sometimes ONL. Normal layer boundaries will appear stretched "
        "or disrupted. Central macular thickness is increased. Look for attention falling on these "
        "cystic regions."
    ),
    "CNV": (
        "ANATOMICAL NOTE — CNV: Expect RPE elevation/detachment and subretinal fluid between the "
        "photoreceptor layer and RPE. The normally flat RPE line will appear dome-shaped or "
        "irregular. Hyperreflective material may be present beneath the RPE."
    ),
    "AMD": (
        "ANATOMICAL NOTE — AMD: Expect drusen as dome-shaped elevations of the RPE. The normally "
        "smooth RPE/Bruch's line will show bumps or undulations. Geographic atrophy appears as "
        "RPE loss with increased choroidal signal penetration."
    ),
    "CSR": (
        "ANATOMICAL NOTE — CSR: Expect a subretinal fluid pocket detaching the neurosensory retina "
        "from the RPE. A hyporeflective space will appear between the photoreceptor layer and RPE. "
        "Layers above this space remain intact — unlike AMD or CNV."
    ),
    "DRUSEN": (
        "ANATOMICAL NOTE — DRUSEN: Expect small dome-shaped hyperreflective deposits beneath the "
        "RPE, causing focal RPE elevations. The RPE line will show localised bumps rather than "
        "being smooth and flat."
    ),
    "MH": (
        "ANATOMICAL NOTE — MH: Expect a full-thickness retinal defect at the fovea. The central "
        "foveal tissue will be completely absent, replaced by a hyporeflective gap. All layers "
        "from ILM to photoreceptors are disrupted at the centre."
    ),
    "DR": (
        "ANATOMICAL NOTE — DR: Expect intraretinal haemorrhages (hyperreflective spots) and "
        "possible microaneurysms. Retinal thickening from oedema may blur the normally distinct "
        "layer boundaries."
    ),
    "NORMAL": (
        "ANATOMICAL NOTE — NORMAL: The scan is expected to closely match the reference image. "
        "Verify all major layers are well-defined with no fluid, deposits, or structural disruption."
    ),
}



# Reference OCT image — load once at startup


_anatomy_ref_b64: str | None = None

def _load_reference_image() -> str | None:
    """
    Load and encode the labeled OCT anatomy reference image once.
    Returns base64 string or None if image not found.
    Image is resized to 300x300 JPEG for minimal token usage.
    """
    global _anatomy_ref_b64
    if _anatomy_ref_b64 is not None:
        return _anatomy_ref_b64
    if not os.path.exists(REFERENCE_OCT_PATH):
        print(f"[Reference] Anatomy reference image not found at {REFERENCE_OCT_PATH}. "
              f"Region mapping will use text-only fallback.")
        return None
    img = Image.open(REFERENCE_OCT_PATH).convert("RGB")
    img.thumbnail((300, 300))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    _anatomy_ref_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    print(f"[Reference] OCT anatomy reference loaded ({len(_anatomy_ref_b64)//1024}KB).")
    return _anatomy_ref_b64



# Helpers



def _image_to_base64(path: str) -> str:
    """Resize to max 800px wide + compress to JPEG 75 to reduce payload size."""
    img = Image.open(path).convert("RGB")
    img.thumbnail((800, 400))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=75)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _call_with_timeout(fn, timeout_sec: int = VISION_TIMEOUT_SEC):
    """Run fn() in a background thread with timeout guard."""
    result = [None]
    error  = [None]

    def target():
        try:
            result[0] = fn()
        except Exception as e:
            error[0] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout=timeout_sec)

    if t.is_alive():
        return None, False
    if error[0]:
        raise error[0]
    return result[0], True



# Model + LLM initialisation


def get_swin_model(model_path, num_classes):
    model = timm.create_model(
        'swinv2_tiny_window8_256.ms_in1k',
        pretrained=False,
        num_classes=num_classes,
    )
    state_dict = torch.load(model_path, map_location=torch.device('cpu'))
    if 'model' in state_dict:
        model.load_state_dict(state_dict['model'])
    else:
        model.load_state_dict(state_dict)
    model.eval()
    return model


swin_model = get_swin_model(MODEL_PATH, NUM_CLASSES)
_load_reference_image()   # pre-load reference OCT image

# Fast 8B — specialists + preliminary report
llm_fast = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=GROQ_API_KEY,
    temperature=0.3,
    max_tokens=800,
)

# Vision — Llama-4-Scout (guarded by timeout)
llm_vision = ChatGroq(
    model="meta-llama/llama-4-scout-17b-16e-instruct",
    api_key=GROQ_API_KEY,
    temperature=0.3,
    max_tokens=800,
)

# 70B — final report only
llm_70b = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY,
    temperature=0.3,
    max_tokens=2048,
)



# Graph nodes


def SwinV2_Classifier(state: AgentState) -> AgentState:
    print(f"[SwinV2_Classifier] Processing: {state['image_path']}")
    img        = Image.open(state['image_path']).convert('RGB')
    img_tensor = INFERENCE_TRANSFORMS(img).unsqueeze(0)

    with torch.no_grad():
        outputs = swin_model(img_tensor)
        probs   = torch.nn.functional.softmax(outputs[0], dim=0)

    return {
        "disease_probabilities": {
            CLASS_NAMES[i]: round(float(probs[i]), 8)
            for i in range(NUM_CLASSES)
        }
    }


def XAI_Generator(state: AgentState) -> AgentState:
    """
    Class-conditional XAI:
      - Attention Rollout (primary) — AMD, CSR, DME, DR, MH, NORMAL
        (80% anatomy alignment for AMD/CSR/DME per evaluation study)
      - GradCAM++ (fallback)       — CNV, DRUSEN
        (40% alignment vs 0% for Attention Rollout on these two classes)

    Both methods use the same output signature so the rest of the
    pipeline is unaffected by which method ran.
    """
    print("[XAI_Generator] Running XAI...")
    img_path = state['image_path']
    probs    = state.get("disease_probabilities", {})
    top_cls  = max(probs, key=probs.get) if probs else "NORMAL"
    os.makedirs("output", exist_ok=True)

    img        = Image.open(img_path).convert('RGB')
    img_tensor = INFERENCE_TRANSFORMS(img).unsqueeze(0)

    # Classes where GradCAM++ outperforms Attention Rollout
    GRADCAMPP_CLASSES = {"CNV", "DRUSEN"}

    if top_cls in GRADCAMPP_CLASSES:
        print(f"[XAI_Generator] Using GradCAM++ for class '{top_cls}'.")
        out_path = "output/xai_overlay.png"
        ar_path, overlay_only_path, _, _ = generate_gradcampp_overlay(
            model=swin_model,
            img_tensor=img_tensor,
            original_img_path=img_path,
            output_path=out_path,
        )
        method_used = "GradCAM++"
    else:
        print(f"[XAI_Generator] Using Attention Rollout for class '{top_cls}'.")
        out_path = "output/xai_overlay.png"
        ar_path, overlay_only_path, _, _ = generate_attention_overlay(
            model=swin_model,
            img_tensor=img_tensor,
            original_img_path=img_path,
            output_path=out_path,
        )
        method_used = "Attention Rollout"

    print(f"[XAI_Generator] {method_used} complete.")

    return {
        "attention_rollout_path":  ar_path,
        "xai_overlay_only_path":   overlay_only_path,
        "xai_method_used":         method_used,
    }


def Shared_Prompt(state: AgentState) -> AgentState:
    print("[Shared_Prompt] Fusing context...")
    disease_probs  = state.get("disease_probabilities", {})
    notes          = state.get("clinical_notes", "None provided.")
    xai_method     = state.get("xai_method_used", "Attention Rollout")

    top_class = max(disease_probs, key=disease_probs.get) if disease_probs else "Unknown"
    top_conf  = disease_probs.get(top_class, 0) * 100

    ranked = sorted(disease_probs.items(), key=lambda x: x[1], reverse=True)
    differential_lines = "\n".join(
        f"  {i+1}. {k} — {v*100:.2f}%"
        for i, (k, v) in enumerate(ranked)
    )

    fused = (
        f"=== PATIENT CLINICAL NOTES ===\n{notes}\n\n"
        f"=== PRIMARY AI DIAGNOSIS ===\n"
        f"Condition : {top_class}\n"
        f"Confidence: {top_conf:.1f}%\n\n"
        f"=== FULL DIFFERENTIAL (ranked by probability) ===\n{differential_lines}\n\n"
        f"=== XAI METHOD ===\n"
        f"{xai_method} heatmap generated. The Ocular Imaging Specialist will "
        f"analyse it visually against the anatomy reference image.\n\n"
        f"=== INSTRUCTIONS ===\n"
        f"Respond ONLY in English. Use exact disease names above. "
        f"Base all clinical reasoning on OCT features for the primary diagnosis."
    )
    # Add this inside Shared_Prompt(), after building fused:
    os.makedirs("results", exist_ok=True)
    with open("results/last_fused_context.txt", "w") as f:
        f.write(fused)
    print("\n========== FUSED CONTEXT ==========")
    print(fused)
    print("====================================\n")
    return {"fused_context": fused}



def Retina_Specialist(state: AgentState) -> AgentState:
    """Fast 8B — focused clinical reasoning on OCT findings."""
    print("[Retina_Specialist] Analysing...")
    prompt = (
        "You are an experienced Retina Specialist reviewing an AI-assisted OCT scan. "
        "Respond ONLY in English.\n\n"
        f"{state.get('fused_context', '')}\n\n"
        "DISEASE STAGING AND RELATIONSHIP CONTEXT — apply where relevant:\n"
        "  • DRUSEN is the hallmark of early/intermediate DRY AMD. It is not a separate "
        "    disease — it represents AMD staging. Always frame DRUSEN findings within the "
        "    AMD spectrum and comment on risk of progression to geographic atrophy or wet AMD (CNV).\n"
        "  • CNV (wet AMD) is a direct complication of AMD/DRUSEN progression. If CNV is "
        "    a top differential alongside DRUSEN or AMD, discuss this progression pathway.\n"
        "  • DME and DR are related — DME is a complication of DR. If both appear in the "
        "    differential, address the underlying diabetic pathology.\n"
        "  • CSR and CNV can appear similar on OCT — address key differentiating features "
        "    (patient age, fluid location, RPE integrity) when these co-appear.\n\n"
        "Provide a focused clinical interpretation (max 250 words):\n"
        "1. Retinal layer integrity — key structural abnormalities expected for this diagnosis.\n"
        "2. Disease-specific OCT features — findings consistent with the primary diagnosis.\n"
        "3. Differential commentary — why the top differentials are less likely, applying "
        "   the disease staging context above where relevant.\n"
        "4. Clinical urgency and recommended next steps.\n"
        "Use precise ophthalmic terminology. English only."
    )
    response = llm_fast.invoke([HumanMessage(content=prompt)])
    print("\n========== RETINA SPECIALIST OUTPUT ==========")
    print(response.content)
    print("====================================\n")
    return {"retina_specialist_output": response.content}


def Ocular_Imaging_Specialist(state: AgentState) -> AgentState:
    """
    Tries Llama-4-Scout vision with the Attention Rollout heatmap AND an OCT
    anatomy reference image. The reference helps the LLM correctly identify
    which retinal layer the attention falls on.

    Fallback to text-only if vision times out or reference unavailable.
    """
    print("[Ocular_Imaging_Specialist] Analysing with vision (timeout guard active)...")

    fused      = state.get("fused_context", "")
    cam_path   = state.get("attention_rollout_path", "")
    probs      = state.get("disease_probabilities", {})
    top_class  = max(probs, key=probs.get) if probs else "NORMAL"
    xai_method = state.get("xai_method_used", "Attention Rollout")

    # Disease-specific anatomy note — tells the LLM how this condition
    # deforms normal layer anatomy before it looks at the heatmap
    disease_note = DISEASE_ANATOMY_CONTEXT.get(top_class, "")

    text_prompt = (
        "You are an expert Ocular Imaging Specialist reviewing an AI-assisted OCT scan. "
        "Respond ONLY in English.\n\n"
        f"{fused}\n\n"
        f"{disease_note}\n\n"
        "Provide a focused imaging report (max 200 words):\n"
        "1. Image quality — scan quality, artefacts, signal strength.\n"
        "2. Attention region — which retinal layer/structure received peak attention "
        "   and does this match the expected pathology location for the primary diagnosis?\n"
        "3. Anatomical correlation — does the attention pattern align with the disease?\n"
        "4. Confidence — does the attention pattern support the AI prediction?\n"
        "Be specific and technical. English only."
    )

    used_vision = False
    ref_b64     = _anatomy_ref_b64  # pre-loaded at startup

    if cam_path and os.path.exists(cam_path):
        try:
            img_b64 = _image_to_base64(cam_path)

            content = []
            if ref_b64:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{ref_b64}"},
                })
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
            })

            if ref_b64:
                vision_prompt = (
                    f"You are an expert Ocular Imaging Specialist. You have been given TWO images:\n"
                    f"  IMAGE 1: A labeled OCT anatomy reference of a NORMAL retina showing all "
                    f"layers (NFL, GCL, IPL, INL, OPL, ONL, Ellipsoid Zone, RPE, choroid).\n"
                    f"  IMAGE 2: A 3-panel {xai_method} heatmap of the PATIENT's OCT scan "
                    f"(panels: original OCT | attention map | overlay).\n\n"
                    f"{fused}\n\n"
                    f"{disease_note}\n\n"
                    f"Using IMAGE 1 as your anatomical coordinate reference and the disease note "
                    f"above to account for how this condition deforms normal anatomy, analyse IMAGE 2:\n"
                    f"1. Image quality — scan quality, artefacts, signal strength.\n"
                    f"2. Attention layer identification — compare the red/yellow region in IMAGE 2 "
                    f"   with the layer boundaries in IMAGE 1, accounting for disease-related "
                    f"   distortions described above. Name the exact retinal layer where peak "
                    f"   attention falls.\n"
                    f"3. Anatomical correlation — does this layer match the expected pathology "
                    f"   location for the primary diagnosis?\n"
                    f"4. Confidence — does the attention pattern support the AI prediction?\n"
                    f"Be specific, referencing named retinal layers. English only. Max 200 words."
                )
            else:
                vision_prompt = (
                    f"You are an expert Ocular Imaging Specialist reviewing a 3-panel "
                    f"{xai_method} heatmap (original OCT | attention map | overlay).\n\n"
                    f"{fused}\n\n"
                    f"{disease_note}\n\n"
                    f"Provide a focused imaging report (max 200 words):\n"
                    f"1. Image quality.\n"
                    f"2. {xai_method} visual analysis — which structures appear red/yellow? "
                    f"   Name the retinal layer and position, accounting for disease distortions.\n"
                    f"3. Anatomical correlation with primary diagnosis.\n"
                    f"4. Confidence assessment.\n"
                    f"English only."
                )

            content.append({"type": "text", "text": vision_prompt})
            message = HumanMessage(content=content)

            def vision_call():
                return llm_vision.invoke([message])

            response, success = _call_with_timeout(vision_call, VISION_TIMEOUT_SEC)

            if success and response is not None:
                used_vision = True
                ref_note    = " (with anatomy reference)" if ref_b64 else ""
                print(f"[Ocular_Imaging_Specialist] Vision call succeeded{ref_note}.")
            else:
                print(f"[Ocular_Imaging_Specialist] Vision timed out — using text fallback.")
                response = llm_fast.invoke([HumanMessage(content=text_prompt)])

        except Exception as e:
            print(f"[Ocular_Imaging_Specialist] Vision error ({e}) — using text fallback.")
            response = llm_fast.invoke([HumanMessage(content=text_prompt)])
    else:
        print("[Ocular_Imaging_Specialist] No heatmap found — using text fallback.")
        response = llm_fast.invoke([HumanMessage(content=text_prompt)])

    mode = "vision+ref" if (used_vision and _anatomy_ref_b64) else \
           "vision" if used_vision else "text-fallback"
    print(f"[Ocular_Imaging_Specialist] Complete ({mode}).")
    print("\n========== OCULAR IMAGING SPECIALIST OUTPUT ==========")
    print(response.content)
    print("===============================================\n")
    return {"ocular_imaging_specialist_output": response.content}


def Preliminary_Report(state: AgentState) -> AgentState:
    """
    RENAMED from Pre_Synthesis.
    Fast 8B draft — the report the doctor sees before giving feedback.
    Short token limit so it returns in seconds.
    """
    print("[Preliminary_Report] Building preliminary report for clinician review...")

    retina  = state.get("retina_specialist_output", "")
    imaging = state.get("ocular_imaging_specialist_output", "")
    notes   = state.get("clinical_notes", "None provided.")
    probs   = state.get("disease_probabilities", {})
    top_cls = max(probs, key=probs.get) if probs else "Unknown"
    top_conf = probs.get(top_cls, 0) * 100

    prompt = (
        "You are generating a Preliminary Medical Report for clinician review.\n"
        "This report is a structured doctor-facing summary before the final report is produced.\n"
        "Respond ONLY in English. Max 400 words.\n\n"
        f"=== AI PRIMARY DIAGNOSIS ===\n{top_cls} ({top_conf:.1f}% confidence)\n\n"
        f"=== CLINICAL NOTES ===\n{notes}\n\n"
        f"=== RETINA SPECIALIST INTERPRETATION ===\n{retina}\n\n"
        f"=== OCULAR IMAGING SPECIALIST INTERPRETATION ===\n{imaging}\n\n"
        "Produce a structured Preliminary Report with exactly these sections:\n"
        "## Summary\n"
        "## Key Findings\n"
        "## Differential Diagnosis\n"
        "## Preliminary Recommendations\n"
        "## Items Requiring Clinician Verification\n"
        "Be concise and clinical. This is a review draft, not the final report."
    )

    llm_draft = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=GROQ_API_KEY,
        temperature=0.2,
        max_tokens=600,
    )
    response = llm_draft.invoke([HumanMessage(content=prompt)])
    print("\n========== PRELIMINARY REPORT OUTPUT ==========")
    print(response.content)
    print("===============================================\n")
    return {
        "preliminary_report": response.content,
        "report_draft":       response.content,   # backwards compat
    }


def Clinician_Review(state: AgentState) -> AgentState:
    """Human-in-the-loop breakpoint — pass-through, interrupted before execution."""
    print("[Clinician_Review] ← BREAKPOINT (waiting for clinician feedback)")
    return state


def Director_Agent(state: AgentState) -> AgentState:
    """
    70B final report — only large model call in the pipeline.
    Synthesises both specialists + clinician feedback into the final report.
    """
    print("[Director_Agent] Generating final report (70B)...")

    feedback = state.get("clinician_feedback", "Approved without changes.")
    retina   = state.get("retina_specialist_output", "")
    imaging  = state.get("ocular_imaging_specialist_output", "")
    probs    = state.get("disease_probabilities", {})
    top_cls  = max(probs, key=probs.get) if probs else "Unknown"
    top_conf = probs.get(top_cls, 0) * 100

    prompt = (
        "You are the Director Agent for an AI-assisted retinal OCT analysis system. "
        "Respond ONLY in English.\n\n"
        f"=== AI PRIMARY DIAGNOSIS ===\n{top_cls} ({top_conf:.1f}% confidence)\n\n"
        f"=== RETINA SPECIALIST ===\n{retina}\n\n"
        f"=== OCULAR IMAGING SPECIALIST ===\n{imaging}\n\n"
        f"=== CLINICIAN FEEDBACK ===\n{feedback}\n\n"
        "Instructions:\n"
        "- Synthesise both specialist interpretations into one coherent final report.\n"
        "- Incorporate ALL clinician feedback and corrections.\n"
        "- Use ONLY disease names and clinical details from the specialist reports.\n"
        "- Treatment guidelines to follow STRICTLY:\n"
        "    MH  → pars plana vitrectomy + ILM peeling (NEVER biopsy)\n"
        "    CNV / DME / DR → anti-VEGF first-line\n"
        "    AMD dry → monitoring + AREDS2 supplements\n"
        "    CSR → observation, PDT if chronic\n"
        "- Do NOT recommend biopsy for any retinal finding.\n"
        "- Leave [Insert ...] placeholders for missing patient data.\n\n"
        "Produce the FINAL report with exactly these sections:\n"
        "# Final Medical Report\n"
        "## Patient Information\n"
        "## Final Diagnosis\n"
        "## Clinical Findings\n"
        "## Imaging Analysis\n"
        "## Treatment Recommendations\n"
        "## Follow-up Plan\n"
        "Be thorough, clinically accurate, and professional."
    )

    response = llm_70b.invoke([HumanMessage(content=prompt)])
    print("\n========== Director Agent OUTPUT ==========")
    print(response.content)
    print("===============================================\n")
    return {"final_report": response.content}



# Graph construction


workflow = StateGraph(AgentState)

workflow.add_node("SwinV2_Classifier",         SwinV2_Classifier)
workflow.add_node("XAI_Generator",             XAI_Generator)          # renamed from GradCAM_Generator
workflow.add_node("Shared_Prompt",             Shared_Prompt)
workflow.add_node("Retina_Specialist",         Retina_Specialist)
workflow.add_node("Ocular_Imaging_Specialist", Ocular_Imaging_Specialist)
workflow.add_node("Preliminary_Report",        Preliminary_Report)     # renamed from Pre_Synthesis
workflow.add_node("Clinician_Review",          Clinician_Review)
workflow.add_node("Director_Agent",            Director_Agent)

workflow.add_edge(START,                       "SwinV2_Classifier")
workflow.add_edge(START,                       "XAI_Generator")
workflow.add_edge("SwinV2_Classifier",         "Shared_Prompt")
workflow.add_edge("XAI_Generator",             "Shared_Prompt")
workflow.add_edge("Shared_Prompt",             "Retina_Specialist")
workflow.add_edge("Shared_Prompt",             "Ocular_Imaging_Specialist")
workflow.add_edge("Retina_Specialist",         "Preliminary_Report")
workflow.add_edge("Ocular_Imaging_Specialist", "Preliminary_Report")
workflow.add_edge("Preliminary_Report",        "Clinician_Review")
workflow.add_edge("Clinician_Review",          "Director_Agent")
workflow.add_edge("Director_Agent",            END)

memory = MemorySaver()
graph  = workflow.compile(
    checkpointer=memory,
    interrupt_before=["Clinician_Review"],
)



# CLI entry-point


if __name__ == "__main__":
    initial_state = {
        "image_path":     "sample_retina_image.jpg",
        "clinical_notes": "Patient reports blurred vision in right eye.",
    }
    config = {"configurable": {"thread_id": "cli-1"}}

    print("=" * 60)
    print("  OCT Retinal Analysis Pipeline  — CLI mode")
    print("=" * 60)

    for _ in graph.stream(initial_state, config, stream_mode="values"):
        pass

    draft = graph.get_state(config).values.get("preliminary_report", "")
    print("\n--- Preliminary Report ---\n", draft)

    feedback = input("\nClinician Feedback (Enter to approve): ").strip() or "Approved."
    graph.update_state(config, {"clinician_feedback": feedback})

    for _ in graph.stream(None, config, stream_mode="values"):
        pass

    print("\n--- Final Report ---")
    print(graph.get_state(config).values.get("final_report", ""))