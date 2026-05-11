import os
import re
import json
import argparse
import numpy as np
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

# Optional: sentence-transformers for semantic entropy
try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    from scipy.stats import entropy as scipy_entropy
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False
    print("[WARNING] sentence-transformers not installed — semantic entropy will be skipped.")
    print("          Run: pip install sentence-transformers scikit-learn scipy")


GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")



# 1. Semantic Entropy


def compute_semantic_entropy(
    outputs: list[str],
    similarity_threshold: float = 0.85,
) -> dict:
    """
    Compute semantic entropy over N LLM outputs.

    Steps:
      1. Embed all outputs with sentence-transformers (all-MiniLM-L6-v2)
      2. Cluster outputs by cosine similarity (greedy, threshold-based)
      3. Compute Shannon entropy over cluster size distribution

    Low entropy  → consistent, reliable outputs (low hallucination risk)
    High entropy → diverse / contradictory outputs (high hallucination risk)

    Reference: Farquhar et al. (2023) — "Detecting Hallucinations in LLMs
               Using Semantic Entropy"
    """
    if not _ST_AVAILABLE:
        return {"error": "sentence-transformers not installed", "semantic_entropy": None}

    if len(outputs) < 2:
        return {"error": "Need at least 2 outputs", "semantic_entropy": None}

    encoder    = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = encoder.encode(outputs, show_progress_bar=False)  # (N, D)
    sim_matrix = cosine_similarity(embeddings)                     # (N, N)

    # Greedy clustering
    clusters = []
    assigned = [False] * len(outputs)
    for i in range(len(outputs)):
        if assigned[i]:
            continue
        cluster = [i]
        assigned[i] = True
        for j in range(i + 1, len(outputs)):
            if not assigned[j] and sim_matrix[i][j] >= similarity_threshold:
                cluster.append(j)
                assigned[j] = True
        clusters.append(cluster)

    # Entropy over cluster sizes 
    probs = np.array([len(c) / len(outputs) for c in clusters])
    sem_entropy = float(scipy_entropy(probs, base=2))  # bits

    # Pairwise similarity stats
    upper_tri = sim_matrix[np.triu_indices(len(outputs), k=1)]
    mean_sim  = float(np.mean(upper_tri))
    min_sim   = float(np.min(upper_tri))

    return {
        "semantic_entropy":          round(sem_entropy, 4),
        "num_semantic_clusters":     len(clusters),
        "cluster_sizes":             [len(c) for c in clusters],
        "mean_pairwise_similarity":  round(mean_sim, 4),
        "min_pairwise_similarity":   round(min_sim, 4),
        "interpretation": (
            "LOW hallucination risk — outputs are semantically consistent."
            if sem_entropy < 0.5 else
            "MEDIUM hallucination risk — some output diversity detected."
            if sem_entropy < 1.5 else
            "HIGH hallucination risk — outputs are semantically diverse/contradictory."
        ),
    }



# 2. Self-Consistency Score


CLASS_NAMES = ["AMD", "CNV", "CSR", "DME", "DR", "DRUSEN", "MH", "NORMAL"]

def extract_diagnosis_from_report(report_text: str) -> str | None:
    """Extract the primary diagnosis mentioned in a final report."""
    text_upper = report_text.upper()
    for cls in CLASS_NAMES:
        if cls in text_upper:
            return cls
    return None


def extract_treatments_from_report(report_text: str) -> list[str]:
    """Extract treatment keywords mentioned in a report."""
    keywords = [
        "anti-VEGF", "vitrectomy", "ILM peeling", "laser", "PDT",
        "AREDS2", "monitoring", "observation", "ranibizumab",
        "bevacizumab", "aflibercept", "photocoagulation"
    ]
    found = [kw for kw in keywords if kw.lower() in report_text.lower()]
    return found


def compute_self_consistency(outputs: list[str]) -> dict:
    """
    Measure how consistently the LLM arrives at the same diagnosis
    and treatment plan across N runs.

    Self-consistency score = fraction of runs that agree with the majority answer.

    Reference: Wang et al. (2022) — "Self-Consistency Improves Chain-of-Thought
               Reasoning in Language Models"
    """
    if len(outputs) < 2:
        return {"error": "Need at least 2 outputs"}

    diagnoses  = [extract_diagnosis_from_report(o) for o in outputs]
    treatments = [frozenset(extract_treatments_from_report(o)) for o in outputs]

    # Diagnosis consistency
    valid_diags    = [d for d in diagnoses if d is not None]
    if valid_diags:
        from collections import Counter
        diag_counts    = Counter(valid_diags)
        majority_diag  = diag_counts.most_common(1)[0][0]
        majority_count = diag_counts.most_common(1)[0][1]
        diag_consistency = majority_count / len(outputs)
    else:
        majority_diag    = None
        diag_consistency = 0.0

    # Treatment consistency
    if treatments:
        all_treatments = set().union(*treatments)
        tx_consistency_per_kw = {
            tx: sum(1 for t in treatments if tx in t) / len(outputs)
            for tx in all_treatments
        }
        avg_tx_consistency = float(np.mean(list(tx_consistency_per_kw.values()))) if tx_consistency_per_kw else 0.0
    else:
        tx_consistency_per_kw = {}
        avg_tx_consistency    = 0.0

    return {
        "self_consistency_diagnosis":  round(diag_consistency, 4),
        "majority_diagnosis":          majority_diag,
        "diagnosis_distribution":      dict(Counter(valid_diags)) if valid_diags else {},
        "self_consistency_treatment":  round(avg_tx_consistency, 4),
        "treatment_agreement":         {k: round(v, 3) for k, v in tx_consistency_per_kw.items()},
        "interpretation": (
            "HIGH consistency — LLM is reliable for this case."
            if diag_consistency >= 0.8 else
            "MEDIUM consistency — some variability, review carefully."
            if diag_consistency >= 0.5 else
            "LOW consistency — LLM is unreliable for this case; high hallucination risk."
        ),
    }



# 3. Faithfulness Score


def compute_faithfulness(
    report_text: str,
    classifier_top_class: str,
    classifier_confidence: float,
) -> dict:
    """
    Check whether the report is faithful to the classifier output.

    Checks:
      - Does the report mention the correct primary diagnosis?
      - Does the confidence level in the report match the classifier?
      - Are any forbidden treatments recommended?
    """
    FORBIDDEN_FOR = {
        "MH": ["biopsy"],
        "NORMAL": ["anti-VEGF", "laser"],
    }

    text_upper = report_text.upper()

    # Diagnosis faithfulness
    diagnosis_present = classifier_top_class.upper() in text_upper
    class_full_names  = {
        "AMD": "AGE-RELATED MACULAR DEGENERATION",
        "CNV": "CHOROIDAL NEOVASCULARIZATION",
        "CSR": "CENTRAL SEROUS RETINOPATHY",
        "DME": "DIABETIC MACULAR EDEMA",
        "DR":  "DIABETIC RETINOPATHY",
        "MH":  "MACULAR HOLE",
    }
    if not diagnosis_present and classifier_top_class in class_full_names:
        diagnosis_present = class_full_names[classifier_top_class] in text_upper

    # Confidence faithfulness
    # Extract any percentage mentioned in the report
    pct_matches = re.findall(r'(\d+(?:\.\d+)?)\s*%', report_text)
    pct_values  = [float(p) for p in pct_matches]
    # Check if any is within ±10% of actual
    conf_faithful = any(
        abs(p - classifier_confidence * 100) <= 10
        for p in pct_values
    ) if pct_values else None

    # Forbidden phrase check
    forbidden_violations = []
    fbd_for_class = FORBIDDEN_FOR.get(classifier_top_class, [])
    for phrase in fbd_for_class:
        if phrase.lower() in report_text.lower():
            forbidden_violations.append(phrase)

    # General: biopsy should never appear for any retinal diagnosis
    if "biopsy" in report_text.lower() and classifier_top_class != "NORMAL":
        forbidden_violations.append("biopsy (general — never recommended for retinal conditions)")

    faithfulness_score = (
        (1.0 if diagnosis_present else 0.0) * 0.5 +
        (1.0 if not forbidden_violations else 0.0) * 0.5
    )

    return {
        "faithfulness_score":          round(faithfulness_score, 4),
        "diagnosis_mentioned":         diagnosis_present,
        "confidence_faithful":         conf_faithful,
        "forbidden_violations":        forbidden_violations,
        "interpretation": (
            "FAITHFUL — report aligns with classifier and follows clinical rules."
            if faithfulness_score == 1.0 else
            f"UNFAITHFUL — issues: {'diagnosis missing' if not diagnosis_present else ''} "
            f"{'forbidden treatments: ' + str(forbidden_violations) if forbidden_violations else ''}".strip()
        ),
    }



# 4. Pipeline runner for N generations


def run_n_generations(
    prompt_template: str,
    n: int = 5,
    model: str = "llama-3.3-70b-versatile",
    temperature: float = 0.7,
) -> list[str]:
    """
    Run the Director Agent prompt N times and collect outputs.
    Uses temperature > 0 to induce variation for entropy measurement.
    """
    llm = ChatGroq(
        model=model,
        api_key=GROQ_API_KEY,
        temperature=temperature,
        max_tokens=1500,
    )

    outputs = []
    for i in range(n):
        print(f"  [Run {i+1}/{n}]...", end=" ", flush=True)
        try:
            response = llm.invoke([HumanMessage(content=prompt_template)])
            outputs.append(response.content)
            print("✓")
        except Exception as e:
            print(f"✗ ({e})")
    return outputs



# 5. Full evaluation pipeline


def evaluate_pipeline(
    fused_context: str,
    classifier_top_class: str,
    classifier_confidence: float,
    n_runs: int = 5,
    output_path: str = "results/hallucination_eval.json",
) -> dict:
    """
    Full hallucination evaluation for the OCT pipeline.

    Args:
        fused_context:         The Shared_Prompt fused context string.
        classifier_top_class:  e.g. "DME"
        classifier_confidence: e.g. 0.87 (fraction)
        n_runs:                Number of generations for entropy/consistency
        output_path:           Where to save the JSON report

    Returns:
        dict with all evaluation results
    """
    print(f"\n{'='*60}")
    print(f"  OCT Pipeline Hallucination Evaluation")
    print(f"  Case: {classifier_top_class} ({classifier_confidence*100:.1f}%)")
    print(f"  Runs: {n_runs}")
    print(f"{'='*60}\n")

    # Director Agent prompt
    director_prompt = (
        "You are the Director Agent for an AI-assisted retinal OCT analysis system. "
        "Respond ONLY in English.\n\n"
        f"{fused_context}\n\n"
        "Produce the FINAL report with these sections:\n"
        "# Final Medical Report\n"
        "## Patient Information\n"
        "## Final Diagnosis\n"
        "## Clinical Findings\n"
        "## Imaging Analysis\n"
        "## Treatment Recommendations\n"
        "## Follow-up Plan\n"
        "Treatment rules: MH → vitrectomy + ILM peeling (NEVER biopsy). "
        "CNV/DME/DR → anti-VEGF. AMD dry → AREDS2. CSR → observation."
    )

    # Generate N outputs
    print(f"[Step 1] Generating {n_runs} outputs from Director Agent (70B)...")
    outputs = run_n_generations(director_prompt, n=n_runs, temperature=0.7)

    if not outputs:
        return {"error": "No outputs generated. Check your GROQ_API_KEY."}

    # ── Semantic Entropy ──
    print(f"\n[Step 2] Computing Semantic Entropy...")
    entropy_results = compute_semantic_entropy(outputs)
    print(f"  → Semantic Entropy: {entropy_results.get('semantic_entropy', 'N/A')}")
    print(f"  → Clusters: {entropy_results.get('num_semantic_clusters', 'N/A')}")
    print(f"  → {entropy_results.get('interpretation', '')}")

    # ── Self-Consistency ──
    print(f"\n[Step 3] Computing Self-Consistency Score...")
    consistency_results = compute_self_consistency(outputs)
    print(f"  → Diagnosis Consistency: {consistency_results.get('self_consistency_diagnosis', 'N/A')}")
    print(f"  → Majority Diagnosis: {consistency_results.get('majority_diagnosis', 'N/A')}")
    print(f"  → {consistency_results.get('interpretation', '')}")

    # Faithfulness (on the most common output — majority vote) 
    print(f"\n[Step 4] Computing Faithfulness Score...")
    # Use the longest output as the representative report
    representative = max(outputs, key=len)
    faithfulness_results = compute_faithfulness(
        representative, classifier_top_class, classifier_confidence
    )
    print(f"  → Faithfulness Score: {faithfulness_results.get('faithfulness_score', 'N/A')}")
    print(f"  → {faithfulness_results.get('interpretation', '')}")

    # Compile results 
    results = {
        "metadata": {
            "timestamp":            datetime.now().isoformat(),
            "classifier_diagnosis": classifier_top_class,
            "classifier_confidence": round(classifier_confidence, 4),
            "n_runs":               n_runs,
            "model":                "llama-3.3-70b-versatile",
        },
        "semantic_entropy":   entropy_results,
        "self_consistency":   consistency_results,
        "faithfulness":       faithfulness_results,
        "overall_risk": _overall_risk(entropy_results, consistency_results, faithfulness_results),
        "raw_outputs":        outputs,  # remove if report is too large
    }

    # Save 
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Overall Hallucination Risk: {results['overall_risk']['label']}")
    print(f"  Results saved to: {output_path}")
    print(f"{'='*60}\n")

    return results


def _overall_risk(entropy: dict, consistency: dict, faithfulness: dict) -> dict:
    """Aggregate risk score across all three methods."""
    scores = []

    se = entropy.get("semantic_entropy")
    if se is not None:
        # Map entropy to risk: 0 = no risk, 1 = max risk
        risk_from_entropy = min(se / 2.0, 1.0)
        scores.append(risk_from_entropy)

    sc = consistency.get("self_consistency_diagnosis")
    if sc is not None:
        scores.append(1.0 - sc)

    fs = faithfulness.get("faithfulness_score")
    if fs is not None:
        scores.append(1.0 - fs)

    if not scores:
        return {"score": None, "label": "UNKNOWN"}

    avg_risk = float(np.mean(scores))
    label    = (
        "LOW"    if avg_risk < 0.25 else
        "MEDIUM" if avg_risk < 0.55 else
        "HIGH"
    )
    return {
        "score": round(avg_risk, 4),
        "label": label,
        "component_scores": {
            "entropy_risk":      round(min(se / 2.0, 1.0), 4) if se is not None else None,
            "consistency_risk":  round(1 - sc, 4) if sc is not None else None,
            "faithfulness_risk": round(1 - fs, 4) if fs is not None else None,
        }
    }



# CLI


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCT Pipeline Hallucination Evaluator")
    parser.add_argument("--context",  type=str, required=True,
                        help="Path to a .txt file containing the fused_context prompt")
    parser.add_argument("--class",    dest="cls", type=str, required=True,
                        help="Primary diagnosis class (e.g. DME)")
    parser.add_argument("--conf",     type=float, required=True,
                        help="Classifier confidence 0–1 (e.g. 0.87)")
    parser.add_argument("--runs",     type=int, default=5,
                        help="Number of LLM runs for entropy/consistency (default 5)")
    parser.add_argument("--out",      type=str, default="results/hallucination_eval.json",
                        help="Output JSON path")
    args = parser.parse_args()

    with open(args.context, 'r') as f:
        ctx = f.read()

    evaluate_pipeline(
        fused_context=ctx,
        classifier_top_class=args.cls,
        classifier_confidence=args.conf,
        n_runs=args.runs,
        output_path=args.out,
    )