import os
import uuid
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
from torchvision import transforms

from main import graph, swin_model
from report_pdf import generate_pdf_report

os.makedirs("output", exist_ok=True)

CLASS_NAMES = ["AMD", "CNV", "CSR", "DME", "DR", "DRUSEN", "MH", "NORMAL"]
CLASS_FULL = {
    "AMD":    "Age-related Macular Degeneration",
    "CNV":    "Choroidal Neovascularization",
    "CSR":    "Central Serous Retinopathy",
    "DME":    "Diabetic Macular Edema",
    "DR":     "Diabetic Retinopathy",
    "DRUSEN": "Drusen Deposits",
    "MH":     "Macular Hole",
    "NORMAL": "Normal Retina",
}

INFERENCE_TRANSFORMS = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

#Page config
st.set_page_config(
    page_title="OculoDx — AI Retinal Diagnostics",
    page_icon="👁",
    layout="wide",
    initial_sidebar_state="expanded",
)

#CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Serif+Display&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp { background: #f0f4f8; }
.main .block-container {
    padding: 1rem 1.6rem 3rem;
    max-width: 1400px;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0b1628;
    border-right: 1px solid #1a2d4a;
    min-width: 280px !important;
}
section[data-testid="stSidebar"] * { color: #c8ddf0 !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #e8f4ff !important; }

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: #0f1f35;
    border: 1.5px dashed #1e4976;
    border-radius: 10px;
}
[data-testid="stFileUploader"] * { color: #7aafd4 !important; }

/* ── Text inputs ── */
section[data-testid="stSidebar"] textarea,
section[data-testid="stSidebar"] input[type="text"] {
    background: #0f1f35 !important;
    border: 1px solid #1e3a5f !important;
    color: #c8ddf0 !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
}
section[data-testid="stSidebar"] textarea::placeholder {
    color: #4a7aa0 !important;
    opacity: 1 !important;
}

/* ── Buttons ── */
.stButton > button {
    width: 100%;
    border-radius: 8px;
    font-weight: 600;
    font-size: 13.5px;
    padding: 0.6rem 1rem;
    transition: all 0.15s ease;
    border: none;
}
.stButton > button[kind="primary"] {
    background: #1a5cb8;
    color: white;
    box-shadow: 0 4px 14px rgba(26,92,184,0.35);
}
.stButton > button[kind="primary"]:hover {
    background: #1e6fd4;
    box-shadow: 0 6px 20px rgba(26,92,184,0.45);
    transform: translateY(-1px);
}
.stButton > button[kind="secondary"] {
    background: #f8fafc;
    color: #1e3a5a;
    border: 1px solid #cbd5e1 !important;
}

/* ── Download button ── */
[data-testid="stDownloadButton"] button {
    background: #0d6e56 !important;
    color: white !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 8px !important;
    box-shadow: 0 4px 14px rgba(13,110,86,0.3) !important;
}

/* ── Cards ── */
.card {
    background: white;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    padding: 20px 22px;
    margin-bottom: 14px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.card-dark {
    background: #0b1628;
    border-radius: 12px;
    border: 1px solid #1a2d4a;
    padding: 20px 22px;
    margin-bottom: 14px;
}
.card-title {
    font-weight: 600;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748b;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid #f1f5f9;
}

/* ── Diagnosis banner ── */
.dx-banner {
    background: linear-gradient(135deg, #0b1e38 0%, #112e50 100%);
    border-radius: 12px;
    border-left: 4px solid #2563eb;
    padding: 16px 22px;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 16px;
}
.dx-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64a0cc;
    margin-bottom: 2px;
}
.dx-value {
    font-family: 'DM Serif Display', serif;
    font-size: 20px;
    color: #e8f4ff;
    margin: 0;
}
.dx-conf-high  { color: #34d399; font-weight: 600; font-size: 14px; }
.dx-conf-mid   { color: #fbbf24; font-weight: 600; font-size: 14px; }
.dx-conf-low   { color: #f87171; font-weight: 600; font-size: 14px; }

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 12px 16px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
[data-testid="stMetricValue"] { color: #1e3a5a !important; font-weight: 700 !important; font-size: 18px !important; }
[data-testid="stMetricLabel"] { color: #94a3b8 !important; font-size: 11px !important; text-transform: uppercase !important; letter-spacing: 0.05em !important; }

/* ── Image comparison ── */
.img-panel {
    background: #0b1628;
    border-radius: 10px;
    padding: 10px;
    border: 1px solid #1a2d4a;
}
.img-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64a0cc;
    margin-bottom: 6px;
    padding-left: 2px;
}

/* ── Report box ── */
.report-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 20px 22px;
    font-family: 'DM Sans', sans-serif;
    font-size: 13.5px;
    line-height: 1.9;
    color: #334155;
    max-height: 420px;
    overflow-y: auto;
}
.report-box h2 {
    font-family: 'DM Serif Display', serif;
    font-size: 15px;
    color: #1e3a5a;
    margin: 16px 0 6px;
    padding-bottom: 4px;
    border-bottom: 1px solid #e2e8f0;
}


/* ── Badges ── */
.badge-info    { background:#eff6ff; border:1px solid #bfdbfe; border-radius:8px; padding:10px 14px; color:#1e40af; font-size:13px; margin:8px 0; }
.badge-success { background:#f0fdf4; border:1px solid #bbf7d0; border-radius:8px; padding:10px 14px; color:#166534; font-size:13px; font-weight:500; margin:8px 0; }
.badge-warn    { background:#fffbeb; border:1px solid #fde68a; border-radius:8px; padding:10px 14px; color:#92400e; font-size:13px; margin:8px 0; }

/* ── Section label ── */
.sec-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    margin: 18px 0 8px;
    display: flex;
    align-items: center;
    gap: 6px;
}
.sec-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #e2e8f0;
}

/* ── Feedback textarea ── */
.main textarea {
    background: #f8fafc !important;
    border: 1px solid #cbd5e1 !important;
    color: #334155 !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
}

/* ── Disclaimer ── */
.disclaimer {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 12px;
    color: #78350f;
    line-height: 1.6;
    margin-top: 12px;
}

/* ── Hide Streamlit chrome ── */
footer { display: none !important; }
#MainMenu { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
</style>
""", unsafe_allow_html=True)


#Session state
def _init():
    defaults = {
        'phase':              'upload',
        'thread_id':          None,
        'disease_probs':      {},
        'xai_path':           '',
        'xai_overlay_only':   '',
        'xai_method_used':    '',
        'preliminary_report': '',
        'final_report':       '',
        'clinical_notes':     '',
        'pdf_path':           '',
        'top_class':          '',
        'top_conf':           0.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()


#Classification result — top class only
def build_top_class_display(disease_probs: dict):
    """Single large bar for the top class + confidence, with runner-up shown small below."""
    if not disease_probs:
        return None
    ranked = sorted(disease_probs.items(), key=lambda x: x[1], reverse=True)
    top_cls,  top_val  = ranked[0]
    sec_cls,  sec_val  = ranked[1] if len(ranked) > 1 else ("—", 0.0)

    fig, ax = plt.subplots(figsize=(7, 1.6))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    # Top class bar
    bar_color = '#1a5cb8' if top_val >= 0.8 else '#d97706' if top_val >= 0.5 else '#dc2626'
    ax.barh([CLASS_FULL.get(top_cls, top_cls)], [top_val * 100],
            color=bar_color, height=0.55, zorder=2)
    ax.text(top_val * 100 - 1.5,  0,
            f'{top_val*100:.1f}%', va='center', ha='right',
            color='white', fontsize=11, fontweight='700')

    # Runner-up ghost bar
    ax.barh([f'2nd: {sec_cls}'], [sec_val * 100],
            color='#e2e8f0', height=0.35, zorder=2)
    ax.text(sec_val * 100 + 0.8, -1,
            f'{sec_val*100:.1f}%', va='center', ha='left',
            color='#94a3b8', fontsize=9)

    ax.set_xlim(0, 115)
    ax.tick_params(left=True, bottom=False, labelbottom=False,
                   colors='#334155', labelsize=10)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout(pad=0.8)
    return fig



# SIDEBAR — Input Panel

with st.sidebar:

    # Brand
    st.markdown("""
    <div style="padding:20px 0 16px;border-bottom:1px solid #1a2d4a;margin-bottom:16px;">
        <div style="display:flex;align-items:center;gap:10px;">
            <span style="font-size:26px;line-height:1;">👁</span>
            <div>
                <div style="font-family:'DM Serif Display',serif;font-size:22px;color:#e8f4ff;line-height:1;">OculoDx</div>
                <div style="font-size:10px;color:#4a7aa0;letter-spacing:0.04em;">AI-Assisted Retinal Diagnosis &amp; Report Generation</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Upload
    st.markdown('<div style="font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:0.06em;color:#4a7aa0;margin-bottom:8px;">Upload OCT Scan</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "OCT",
        type=["jpg", "jpeg", "png", "bmp"],
        label_visibility="collapsed",
        help="Upload a retinal OCT B-scan image",
    )
    if uploaded_file:
        st.image(
            Image.open(uploaded_file).convert('RGB'),
            use_container_width=True,
        )

    st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)

    # Clinical Notes
    st.markdown('<div style="font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:0.06em;color:#4a7aa0;margin-bottom:8px;">Clinical Notes <span style="color:#2a4a6a;font-size:10px;">(optional)</span></div>', unsafe_allow_html=True)
    clinical_notes = st.text_area(
        "notes",
        placeholder=(
            "e.g. 62-year-old male, gradual central vision loss OD over 6 weeks. "
            "Known T2DM. Prior anti-VEGF 3 months ago."
        ),
        height=130,
        label_visibility="collapsed",
    )

    st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)

    run_btn = st.button(
        "▶  Run Analysis",
        type="primary",
        disabled=(uploaded_file is None),
        use_container_width=True,
    )

    st.markdown("---")
    if st.button("↺  New Case", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        _init()
        st.rerun()



# MAIN — Header

if st.session_state.phase == 'upload':
    st.markdown("""
    <div style="background:white;border-radius:14px;border:1px solid #e2e8f0;
                padding:48px 36px;text-align:center;margin-bottom:20px;
                box-shadow:0 2px 8px rgba(0,0,0,0.06);">
        <div style="font-size:42px;margin-bottom:14px;">👁</div>
        <div style="font-family:'DM Serif Display',serif;font-size:30px;color:#0b1e38;margin-bottom:10px;">
            OculoDx
        </div>
        <div style="color:#64748b;font-size:14px;max-width:420px;margin:0 auto;line-height:1.8;">
            Upload a retinal OCT B-scan using the sidebar and add optional clinical notes to begin.
        </div>
    </div>
    """, unsafe_allow_html=True)



# RUN PIPELINE

if run_btn and uploaded_file is not None:
    thread_id = str(uuid.uuid4())[:8]
    img_path  = f"output/input_{thread_id}.jpg"
    Image.open(uploaded_file).convert('RGB').save(img_path)
    notes = clinical_notes.strip() if clinical_notes.strip() else "None provided."

    config        = {"configurable": {"thread_id": thread_id}}
    initial_state = {"image_path": img_path, "clinical_notes": notes}

    with st.spinner("Analysing OCT scan, please wait…"):
        try:
            for _ in graph.stream(initial_state, config, stream_mode="values"):
                pass

            snap          = graph.get_state(config)
            vals          = snap.values
            disease_probs = vals.get("disease_probabilities", {})
            xai_path         = vals.get("attention_rollout_path", "")
            xai_overlay_only = vals.get("xai_overlay_only_path", "")
            xai_method       = vals.get("xai_method_used", "Attention Rollout")
            preliminary   = vals.get("preliminary_report", vals.get("report_draft", ""))
            top_class     = max(disease_probs, key=disease_probs.get) if disease_probs else "Unknown"
            top_conf      = disease_probs.get(top_class, 0) * 100

            st.session_state.update({
                'thread_id':          thread_id,
                'disease_probs':      disease_probs,
                'xai_path':           xai_path,
                'xai_overlay_only':   xai_overlay_only,
                'xai_method_used':    xai_method,
                'preliminary_report': preliminary,
                'clinical_notes':     notes,
                'top_class':          top_class,
                'top_conf':           top_conf,
                'phase':              'results',
            })
            st.rerun()

        except Exception as e:
            st.error(f"Pipeline error: {e}")
            st.exception(e)



# RESULTS + CLINICIAN REVIEW PHASE

if st.session_state.phase in ('results', 'final'):

    top_class  = st.session_state.top_class
    top_conf   = st.session_state.top_conf
    xai_method = st.session_state.xai_method_used
    probs      = st.session_state.disease_probs
    ranked     = sorted(probs.items(), key=lambda x: x[1], reverse=True)

    conf_cls = "dx-conf-high" if top_conf >= 80 else "dx-conf-mid" if top_conf >= 50 else "dx-conf-low"
    runner   = f"{ranked[1][0]}  {ranked[1][1]*100:.1f}%" if len(ranked) > 1 else "—"

    # ── Diagnosis banner ──
    st.markdown(f"""
    <div class="dx-banner">
        <div style="flex:1;">
            <div class="dx-label">Primary Diagnosis</div>
            <div class="dx-value">{top_class} — {CLASS_FULL.get(top_class, '')}</div>
        </div>
        <div style="text-align:right;">
            <div class="dx-label">Confidence</div>
            <div class="{conf_cls}">{top_conf:.1f}%</div>
        </div>
        <div style="text-align:right;padding-left:24px;border-left:1px solid #1a3a5a;">
            <div class="dx-label">2nd Differential</div>
            <div style="color:#c8ddf0;font-size:13px;font-weight:500;">{runner}</div>
        </div>
        <div style="text-align:right;padding-left:24px;border-left:1px solid #1a3a5a;">
            <div class="dx-label">XAI Method</div>
            <div style="color:#c8ddf0;font-size:13px;font-weight:500;">{xai_method}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Two-column layout: Analysis | Report ─
    col_analysis, col_report = st.columns([1.15, 1], gap="large")

    # LEFT — Analysis 
    with col_analysis:

        # Classification chart
        st.markdown('<div class="card-title" style="font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:0.06em;color:#64748b;">Classification Result</div>', unsafe_allow_html=True)
        fig = build_top_class_display(probs)
        if fig:
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # Image comparison
        st.markdown('<div class="sec-label">Imaging Analysis</div>', unsafe_allow_html=True)

        xai_path = st.session_state.xai_path

        if xai_path and os.path.exists(xai_path):
            # Show the 3-panel heatmap image directly (it already contains original + map + overlay)
            st.markdown('<div class="img-panel">', unsafe_allow_html=True)
            st.image(
                xai_path,
                caption=f"{xai_method} — Original OCT  ·  Attention Map  ·  Overlay",
                use_container_width=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="badge-info" style="font-size:12px;">🔬 <strong>{xai_method}</strong> — '
                f'Red/yellow = high attention · Blue = low attention</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="badge-warn">⚠️ XAI overlay not found.</div>', unsafe_allow_html=True)

    # RIGHT — Report
    with col_report:

        if st.session_state.phase == 'results':

            # Preliminary Report
            st.markdown('<div class="sec-label">Preliminary Report</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="badge-info" style="font-size:12px;">📋 AI-generated draft — review findings and provide feedback below before finalising.</div>',
                unsafe_allow_html=True,
            )

            prelim = st.session_state.preliminary_report
            # Render as clean HTML
            prelim_html = (prelim
                .replace("## ", "<h2>").replace("\n\n", "</h2><p>")
                .replace(chr(10), "<br>"))
            st.markdown(
                f'<div class="report-box">{prelim_html}</div>',
                unsafe_allow_html=True,
            )

            # Clinician feedback
            st.markdown('<div class="sec-label">Clinician Feedback</div>', unsafe_allow_html=True)
            feedback = st.text_area(
                "feedback",
                placeholder=(
                    "Leave blank to approve as-is.\n"
                    "Or enter corrections, additional findings, or specific instructions…"
                ),
                height=110,
                label_visibility="collapsed",
            )

            c1, c2 = st.columns([1.4, 1])
            with c1:
                approve_btn = st.button("✓  Approve & Generate Final Report", type="primary", use_container_width=True)
            with c2:
                st.button("✎  Approve with Edits", use_container_width=True)

            if approve_btn:
                config  = {"configurable": {"thread_id": st.session_state.thread_id}}
                fb_text = feedback.strip() if feedback.strip() else "Approved without changes."

                with st.spinner("Director Agent generating final report…"):
                    try:
                        graph.update_state(config, {"clinician_feedback": fb_text})
                        for _ in graph.stream(None, config, stream_mode="values"):
                            pass

                        final_vals   = graph.get_state(config).values
                        final_report = final_vals.get("final_report", "Error: no report generated.")

                        pdf_path = f"output/report_{st.session_state.thread_id}.pdf"
                        generate_pdf_report(
                            final_report_md=final_report,
                            disease_probs=st.session_state.disease_probs,
                            gradcam_path=st.session_state.xai_path,
                            overlay_only_path=st.session_state.xai_overlay_only,
                            output_path=pdf_path,
                            clinical_notes=st.session_state.clinical_notes,
                            xai_method=st.session_state.xai_method_used,
                        )

                        st.session_state.final_report = final_report
                        st.session_state.pdf_path     = pdf_path
                        st.session_state.phase        = 'final'
                        st.rerun()

                    except Exception as e:
                        st.error(f"Error: {e}")
                        st.exception(e)

        # ── Final report ──
        if st.session_state.phase == 'final':

            st.markdown(
                '<div class="badge-success">✅ Final report generated and approved.</div>',
                unsafe_allow_html=True,
            )

            st.markdown('<div class="sec-label">Final Medical Report</div>', unsafe_allow_html=True)

            final_html = (st.session_state.final_report
                .replace("## ", "<h2>").replace("\n\n", "</h2><p>")
                .replace(chr(10), "<br>"))
            st.markdown(
                f'<div class="report-box" style="max-height:520px;">{final_html}</div>',
                unsafe_allow_html=True,
            )

            st.markdown("<br>", unsafe_allow_html=True)

            if st.session_state.pdf_path and os.path.exists(st.session_state.pdf_path):
                with open(st.session_state.pdf_path, 'rb') as f:
                    st.download_button(
                        label="⬇  Download PDF Report",
                        data=f,
                        file_name=f"OculoDx_Report_{st.session_state.thread_id}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )

            st.markdown("""
            <div class="disclaimer">
                <strong>Clinical Disclaimer:</strong> This report was generated with AI assistance.
                It is intended to support, not replace, clinical judgment. All findings must be
                verified by a qualified ophthalmologist before any clinical decisions are made.
            </div>
            """, unsafe_allow_html=True)