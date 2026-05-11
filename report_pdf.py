import os
import re
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate,
    Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image as RLImage, KeepTogether,
    PageBreak,
)
from reportlab.platypus.flowables import HRFlowable

# Colour palette
NAVY        = colors.HexColor('#0f2a4a')
BLUE        = colors.HexColor('#1d6fa4')
LIGHT_BLUE  = colors.HexColor('#e8f4fd')
TEAL        = colors.HexColor('#0d9488')
AMBER       = colors.HexColor('#d97706')
RED_SOFT    = colors.HexColor('#dc2626')
GREY_LIGHT  = colors.HexColor('#f1f5f9')
GREY_MID    = colors.HexColor('#94a3b8')
GREY_TEXT   = colors.HexColor('#334155')
WHITE       = colors.white
BLACK       = colors.black


# Page layout helpers

def _header_footer(canvas, doc):
    canvas.saveState()
    W, H = A4

    # Header bar
    canvas.setFillColor(NAVY)
    canvas.rect(0, H - 22*mm, W, 22*mm, fill=1, stroke=0)
    canvas.setFillColor(WHITE)
    canvas.setFont('Helvetica-Bold', 13)
    canvas.drawString(15*mm, H - 14*mm, 'OculoDx — AI-Assisted Retinal Diagnostic Report')
    canvas.setFont('Helvetica', 9)
    canvas.drawRightString(W - 15*mm, H - 14*mm,
                           f'Generated: {datetime.now().strftime("%d %b %Y  %H:%M")}')

    # Footer bar
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, W, 12*mm, fill=1, stroke=0)
    canvas.setFillColor(WHITE)
    canvas.setFont('Helvetica', 8)
    canvas.drawString(15*mm, 4*mm,
                      'AI-ASSISTED REPORT — For clinical review only. '
                      'Not a substitute for professional medical judgment.')
    canvas.drawRightString(W - 15*mm, 4*mm, f'Page {doc.page}')

    canvas.restoreState()


def _build_styles():
    base = getSampleStyleSheet()

    styles = {
        'title': ParagraphStyle('title',
            fontSize=20, fontName='Helvetica-Bold',
            textColor=NAVY, spaceAfter=4, alignment=TA_CENTER),

        'subtitle': ParagraphStyle('subtitle',
            fontSize=10, fontName='Helvetica',
            textColor=GREY_MID, spaceAfter=12, alignment=TA_CENTER),

        'section': ParagraphStyle('section',
            fontSize=12, fontName='Helvetica-Bold',
            textColor=WHITE, spaceAfter=2, spaceBefore=14,
            leftIndent=0),

        'body': ParagraphStyle('body',
            fontSize=9.5, fontName='Helvetica',
            textColor=GREY_TEXT, spaceAfter=5, leading=14),

        'body_bold': ParagraphStyle('body_bold',
            fontSize=9.5, fontName='Helvetica-Bold',
            textColor=GREY_TEXT, spaceAfter=4, leading=14),

        'bullet': ParagraphStyle('bullet',
            fontSize=9.5, fontName='Helvetica',
            textColor=GREY_TEXT, spaceAfter=4, leading=14,
            leftIndent=12, bulletIndent=0),

        'small': ParagraphStyle('small',
            fontSize=8, fontName='Helvetica',
            textColor=GREY_MID, spaceAfter=3),

        'disclaimer': ParagraphStyle('disclaimer',
            fontSize=8, fontName='Helvetica-Oblique',
            textColor=GREY_MID, spaceAfter=4, alignment=TA_CENTER),
    }
    return styles


def _section_header(title: str, styles: dict):
    """Returns a coloured section header block."""
    header_para = Paragraph(f'  {title}', styles['section'])
    tbl = Table([[header_para]], colWidths=[175*mm])
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), BLUE),
        ('ROUNDEDCORNERS', [4]),
        ('TOPPADDING',    (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING',   (0, 0), (-1, -1), 8),
    ]))
    return tbl


def _info_table(rows: list, styles: dict):
    """Two-column label/value info table."""
    data = [[Paragraph(f'<b>{k}</b>', styles['body']),
             Paragraph(str(v), styles['body'])] for k, v in rows]
    tbl = Table(data, colWidths=[50*mm, 125*mm])
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), GREY_LIGHT),
        ('GRID',       (0, 0), (-1, -1), 0.3, GREY_MID),
        ('TOPPADDING',    (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING',   (0, 0), (-1, -1), 6),
        ('VALIGN',        (0, 0), (-1, -1), 'TOP'),
    ]))
    return tbl


def _top_class_card(disease_probs: dict, styles: dict):
    """Single-row card showing only the top predicted class and its confidence."""
    ranked    = sorted(disease_probs.items(), key=lambda x: x[1], reverse=True)
    top_name, top_prob = ranked[0]
    top_pct   = top_prob * 100
    conf_color = TEAL if top_pct >= 80 else AMBER if top_pct >= 50 else RED_SOFT

    # Bar — scale 100% → 100 block chars
    bar_filled = '█' * int(top_pct * 1.1 / 4)

    data = [
        [
            Paragraph('<b>Predicted Condition</b>', styles['body']),
            Paragraph(f'<font color="#{conf_color.hexval()[2:]}"><b>{top_name}</b></font>',
                      styles['body']),
            Paragraph('<b>Confidence</b>', styles['body']),
            Paragraph(f'<font color="#{conf_color.hexval()[2:]}"><b>{top_pct:.1f}%</b></font>',
                      styles['body']),
        ],
        [
            Paragraph('Probability Bar', styles['small']),
            Paragraph(
                f'<font color="#{conf_color.hexval()[2:]}">{bar_filled}</font>',
                styles['body'],
            ),
            Paragraph('', styles['body']),
            Paragraph('', styles['body']),
        ],
    ]
    tbl = Table(data, colWidths=[38*mm, 55*mm, 30*mm, 52*mm])
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), LIGHT_BLUE),
        ('BOX',        (0, 0), (-1, -1), 1.5, BLUE),
        ('SPAN',       (1, 1), (3, 1)),   # bar spans remaining columns
        ('TOPPADDING',    (0, 0), (-1, -1), 7),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
        ('LEFTPADDING',   (0, 0), (-1, -1), 8),
        ('VALIGN',        (0, 0), (-1, -1), 'MIDDLE'),
        ('LINEBELOW',     (0, 0), (-1, 0), 0.5, BLUE),
    ]))
    return tbl


# Markdown → Reportlab flowables

def _md_to_flowables(md_text: str, styles: dict) -> list:
    """
    Minimal Markdown parser → ReportLab Paragraph flowables.
    Handles: ## headings, **bold**, bullet lists (- or *), plain paragraphs.
    """
    flowables = []
    lines = md_text.strip().split('\n')

    for line in lines:
        line = line.rstrip()

        if not line:
            flowables.append(Spacer(1, 4))
            continue

        # Skip top-level # title (already in header)
        if line.startswith('# '):
            continue

        # ## Section heading → KeepTogether block (header + first paragraph)
        if line.startswith('## '):
            text = line[3:].strip()
            flowables.append(Spacer(1, 8))
            flowables.append(KeepTogether([
                _section_header(text, styles),
                Spacer(1, 4),
            ]))
            continue

        # ### Sub-heading
        if line.startswith('### '):
            text = line[4:].strip()
            flowables.append(Paragraph(f'<b>{text}</b>', styles['body_bold']))
            continue

        # Bullet point
        stripped = line.lstrip()
        if stripped.startswith('- ') or stripped.startswith('* ') or stripped.startswith('• '):
            text = stripped[2:].strip()
            text = _inline_md(text)
            flowables.append(Paragraph(f'• {text}', styles['bullet']))
            continue

        # Numbered list
        if re.match(r'^\d+\.\s', stripped):
            text = re.sub(r'^\d+\.\s', '', stripped)
            text = _inline_md(text)
            flowables.append(Paragraph(f'• {text}', styles['bullet']))
            continue

        # Normal paragraph
        text = _inline_md(line)
        flowables.append(Paragraph(text, styles['body']))

    return flowables


def _inline_md(text: str) -> str:
    """Convert **bold** and *italic* inline markdown to ReportLab XML."""
    # **bold**
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    # *italic*
    text = re.sub(r'\*(.+?)\*', r'<i>\1</i>', text)
    # Escape bare & that aren't already entities
    text = re.sub(r'&(?!#?\w+;)', '&amp;', text)
    return text


#  Main public function

def generate_pdf_report(
    final_report_md:   str,
    disease_probs:     dict,
    gradcam_path:      str,           # 3-panel XAI figure path (kept for API compat)
    output_path:       str,
    clinical_notes:    str = "Not provided.",
    xai_method:        str = "Attention Rollout",
    overlay_only_path: str = "",      # clean overlay PNG — no colorbar or axes
) -> str:
    """
    Build a styled A4 PDF and save to output_path.
    gradcam_path accepts the XAI overlay image path (any method).
    Returns output_path.
    """
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    styles = _build_styles()

    # ── Document template ──
    doc = BaseDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=15*mm, rightMargin=15*mm,
        topMargin=28*mm, bottomMargin=18*mm,
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin,
                  doc.width, doc.height, id='main')
    template = PageTemplate(id='main', frames=[frame], onPage=_header_footer)
    doc.addPageTemplates([template])

    story = []
    W = 175*mm   # usable width

    # ── Opening spacer + HR only — title is already in the page header bar ──
    story.append(Spacer(1, 4*mm))
    story.append(HRFlowable(width=W, thickness=1.5, color=BLUE, spaceAfter=10))

    # ── AI Diagnosis summary card ──
    if disease_probs:
        top_cls  = max(disease_probs, key=disease_probs.get)
        top_conf = disease_probs[top_cls] * 100
        diag_color = TEAL if top_conf >= 80 else AMBER if top_conf >= 50 else RED_SOFT

        diag_data = [[
            Paragraph('<b>Primary AI Diagnosis</b>', styles['body']),
            Paragraph(f'<font color="#{diag_color.hexval()[2:]}"><b>{top_cls}</b></font>',
                      styles['body']),
            Paragraph('<b>Confidence</b>', styles['body']),
            Paragraph(f'<font color="#{diag_color.hexval()[2:]}"><b>{top_conf:.1f}%</b></font>',
                      styles['body']),
        ]]
        diag_tbl = Table(diag_data, colWidths=[40*mm, 50*mm, 35*mm, 50*mm])
        diag_tbl.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), LIGHT_BLUE),
            ('BOX',        (0, 0), (-1, -1), 1.5, BLUE),
            ('TOPPADDING',    (0, 0), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('LEFTPADDING',   (0, 0), (-1, -1), 8),
        ]))
        story.append(diag_tbl)
        story.append(Spacer(1, 8))

    # ── Top-class classification card (high-confidence result only) ──
    if disease_probs:
        story.append(_section_header('Classification Result', styles))
        story.append(Spacer(1, 4))
        story.append(_top_class_card(disease_probs, styles))
        story.append(Spacer(1, 10))

    # ── XAI overlay image — clean overlay only (no colorbar/axes) ──
    # overlay_only_path is saved by plt.imsave in attentionrollout.py / gradcampp.py
    # as a pure numpy array — no matplotlib figure artifacts.
    # Fall back to 3-panel figure if overlay_only not available.
    img_to_embed  = overlay_only_path if (overlay_only_path and os.path.exists(overlay_only_path)) \
                    else gradcam_path if (gradcam_path and os.path.exists(gradcam_path)) \
                    else None

    if img_to_embed:
        # overlay_only is 256x256 square; 3-panel fallback is 14:5 ratio
        is_square    = (img_to_embed == overlay_only_path)
        embed_w      = W * 0.55 if is_square else W
        embed_h      = embed_w  if is_square else W * (5.0 / 14.0)
        story.append(KeepTogether([
            _section_header(f'Explainability Analysis ({xai_method})', styles),
            Spacer(1, 4),
            Paragraph(
                'The overlay below shows the attention map superimposed on the original '
                'OCT scan. Red/yellow indicates high model attention; blue indicates low attention.',
                styles['small'],
            ),
            Spacer(1, 6),
            RLImage(img_to_embed, width=embed_w, height=embed_h),
            Spacer(1, 10),
        ]))
    else:
        story.append(Spacer(1, 4))

    # ── Clinical notes ──
    story.append(KeepTogether([
        _section_header('Clinical Notes', styles),
        Spacer(1, 4),
        Paragraph(_inline_md(clinical_notes), styles['body']),
        Spacer(1, 10),
    ]))

    # ── Main report body (from LLM) ──
    story.append(_section_header('Specialist Report', styles))
    story.append(Spacer(1, 4))
    story += _md_to_flowables(final_report_md, styles)
    story.append(Spacer(1, 10))

    # ── Disclaimer ──
    story.append(HRFlowable(width=W, thickness=0.5, color=GREY_MID, spaceAfter=6))
    story.append(Paragraph(
        'This report was generated with AI assistance and is intended to support, '
        'not replace, clinical judgment. All findings must be verified by a qualified '
        'ophthalmologist before any clinical decisions are made.',
        styles['disclaimer'],
    ))

    doc.build(story)
    return output_path