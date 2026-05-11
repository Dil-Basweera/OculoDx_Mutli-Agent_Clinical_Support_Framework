"""
state.py — AgentState definition for the LangGraph OCT pipeline.
"""

from typing import TypedDict, Optional, Dict

class AgentState(TypedDict):
    #  Inputs
    image_path:     str
    clinical_notes: Optional[str]

    # Vision Analysis
    disease_probabilities:  Dict[str, float]
    attention_rollout_path: str           # path to 3-panel XAI figure
    xai_overlay_only_path:  str           # path to clean overlay (no colorbar/axes)
    xai_method_used:        Optional[str] # "Attention Rollout" or "GradCAM++"

    # Context Fusion
    fused_context: str

    # Specialists 
    retina_specialist_output:         str
    ocular_imaging_specialist_output: str

    # Human-in-the-Loop
    preliminary_report: str              # doctor-facing draft before feedback
    report_draft:       Optional[str]    # backwards compat alias
    clinician_feedback: Optional[str]

    # Final Output
    final_report: str