"""
helpers.py
==========
Utility Functions & PDF Report Generation Module
Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP
"""

import os
import sys
import json
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import Config

REPORTS_DIR = Config.REPORTS_DIR
os.makedirs(REPORTS_DIR, exist_ok=True)


class NumberedCanvas:
    """
    Two-pass canvas to dynamically compute and draw total page numbers and running headers/footers.
    """
    def __init__(self, *args, **kwargs):
        self._saved_page_states = []

    def __call__(self, *args, **kwargs):
        from reportlab.pdfgen import canvas
        self._saved_page_states = []
        canv = canvas.Canvas(*args, **kwargs)
        orig_showPage = canv.showPage
        orig_save = canv.save

        def my_showPage():
            # Buffer page state for Pass 2 without emitting an undecorated Pass 1 page.
            self._saved_page_states.append(dict(canv.__dict__))
            canv._startPage()

        def my_save():
            num_pages = len(self._saved_page_states)
            for state in self._saved_page_states:
                canv.__dict__.update(state)
                self.draw_page_decorations(canv, num_pages)
                orig_showPage()
            orig_save()

        canv.showPage = my_showPage
        canv.save = my_save
        return canv

    def draw_page_decorations(self, canvas, num_pages):
        from reportlab.lib.units import cm
        from reportlab.lib import colors

        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))

        # Running Header (pages after first)
        if canvas._pageNumber > 1:
            canvas.drawString(1.8 * cm, 28.5 * cm, "Child Development Assessment Report — Explainable AI Decision-Support")
            canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
            canvas.setLineWidth(0.5)
            canvas.line(1.8 * cm, 28.3 * cm, 19.2 * cm, 28.3 * cm)

        # Running Footer (all pages)
        footer_text = f"Page {canvas._pageNumber} of {num_pages}"
        canvas.drawRightString(19.2 * cm, 1.0 * cm, footer_text)
        canvas.drawString(1.8 * cm, 1.0 * cm, "Confidential — Decision-Support Screening Tool (Not a Medical Diagnosis)")
        canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
        canvas.setLineWidth(0.5)
        canvas.line(1.8 * cm, 1.3 * cm, 19.2 * cm, 1.3 * cm)
        canvas.restoreState()


def generate_pdf_report(screening: dict, child: dict, user: dict,
                        top_features: list = None,
                        positive_contributions: list = None,
                        negative_contributions: list = None,
                        recommendations: list = None,
                        domain_analysis: dict = None,
                        output_filename: str = None) -> str:
    """
    Generates a professional, clinical-grade PDF screening report using ReportLab.
    Title: Child Development Assessment Report

    Handles:
    - Child assessment details
    - Random Forest prediction & probabilities
    - SHAP contribution factors & embedded visualizations
    - Running headers, footers, and page numbers
    - Robust handling of missing or partial input fields
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, Image
        )
    except ImportError:
        print("ReportLab is not installed. PDF generation skipped.")
        return None

    # Defensive default data unpacking
    screening = screening or {}
    child     = child or {}
    user      = user or {}

    # File naming
    if output_filename:
        pdf_path = os.path.join(REPORTS_DIR, output_filename)
    else:
        fname = f"screening_report_{screening.get('id', 'sample')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        pdf_path = os.path.join(REPORTS_DIR, fname)

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm
    )

    styles = getSampleStyleSheet()
    story = []

    # Typography styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#1e3a8a"),
        spaceAfter=4,
        alignment=0
    )
    subtitle_style = ParagraphStyle(
        "SubTitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#475569"),
        spaceAfter=8
    )
    h2_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=8,
        spaceAfter=4
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#334155")
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=7.5,
        leading=10.5,
        textColor=colors.HexColor("#64748b")
    )

    # 1. Document Title
    story.append(Paragraph("<b>Child Development Assessment Report</b>", title_style))
    story.append(Paragraph("Explainable AI Clinical Decision-Support System | Random Forest & SHAP", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1e3a8a"), spaceAfter=8))

    # 2. Administrative Metadata Table
    screened_at = str(screening.get("screened_at", datetime.now().strftime("%Y-%m-%d %H:%M")))[:16]
    meta_data = [
        ["Report ID:", f"SCR-{screening.get('id', 0):05d}", "Assessment Date:", screened_at],
        ["Evaluator / Parent:", str(user.get("name", "Parent / Evaluator")), "Child Profile ID:", f"CHD-{child.get('id', 0):04d}"]
    ]
    t_meta = Table(meta_data, colWidths=[4*cm, 5*cm, 4*cm, 4.4*cm])
    t_meta.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#475569")),
        ("TEXTCOLOR", (2, 0), (2, -1), colors.HexColor("#475569")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_meta)
    story.append(Spacer(1, 0.25*cm))

    # 3. Child Demographic Details
    story.append(Paragraph("1. Child Profile & Clinical History", h2_style))
    child_info = [
        ["Child Name:", str(child.get("name", "N/A")), "Age:", f"{child.get('age', 'N/A')} Years"],
        ["Gender:", str(child.get("gender", "N/A")), "Date of Birth:", str(child.get("dob") or "Not recorded")],
        ["Family PDD History:", "Yes" if screening.get("family_member_with_pdd") == 1 else "No",
         "Prior Screening:", "Yes" if screening.get("previous_screening") == 1 else "No"]
    ]
    t_child = Table(child_info, colWidths=[4*cm, 5*cm, 4*cm, 4.4*cm])
    t_child.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("PADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t_child)
    story.append(Spacer(1, 0.3*cm))

    # 4. AI Prediction Summary
    story.append(Paragraph("2. AI Prediction & Probability Assessment", h2_style))
    prediction   = str(screening.get("prediction", "N/A"))
    prob_delayed = float(screening.get("probability_delayed", 0.0) or 0.0)
    prob_normal  = float(screening.get("probability_normal", 0.0) or 0.0)
    is_delayed   = (prediction == "Delayed")

    pred_bg    = colors.HexColor("#fef2f2") if is_delayed else colors.HexColor("#f0fdf4")
    pred_color = colors.HexColor("#dc2626") if is_delayed else colors.HexColor("#16a34a")

    pred_data = [
        ["Screening Outcome:", prediction, "Decision Threshold:", f"{float(screening.get('threshold_used', 0.50) or 0.50):.2f}"],
        ["Probability (Delayed):", f"{prob_delayed*100:.1f}%", "Probability (Normal):", f"{prob_normal*100:.1f}%"],
        ["Screening Score (Q1-10):", f"{screening.get('screening_score', 0)} / 10", "AI Confidence:", f"{max(prob_delayed, prob_normal)*100:.1f}%"]
    ]
    t_pred = Table(pred_data, colWidths=[4.2*cm, 4.5*cm, 4*cm, 4.7*cm])
    t_pred.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), pred_bg),
        ("BOX", (0, 0), (-1, -1), 1, pred_color),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (1, 0), (1, 0), pred_color),
        ("FONTNAME", (1, 0), (1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (1, 0), (1, 0), 10),
        ("PADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t_pred)
    story.append(Spacer(1, 0.3*cm))

    # 5. Core Developmental Domain Scores
    story.append(Paragraph("3. Assessed Milestone Domain Scores (Scale 1–10)", h2_style))
    score_items = [
        ("Comprehension", screening.get("comprehension_score", 5)),
        ("Expression", screening.get("expression_score", 5)),
        ("Speech Clarity", screening.get("speech_clarity_score", 5)),
        ("Vocabulary", screening.get("vocabulary_score", 5)),
        ("Attention Span", screening.get("attention_span_score", 5)),
        ("Social Interaction", screening.get("social_interaction_score", 5)),
        ("Gross Motor Skills", screening.get("gross_motor_skills_score", 5)),
        ("Fine Motor Skills", screening.get("fine_motor_skills_score", 5)),
        ("Coordination", screening.get("coordination_score", 5)),
        ("Sensory Processing", screening.get("sensory_processing_score", 5)),
        ("Behavioral Regulation", screening.get("behavioral_regulation_score", 5)),
        ("Emotional Control", screening.get("emotional_control_score", 5)),
    ]
    t_scores_data = [["Clinical Domain", "Score", "Clinical Domain", "Score"]]
    for i in range(0, len(score_items), 2):
        d1, s1 = score_items[i]
        d2, s2 = score_items[i+1] if i+1 < len(score_items) else ("", "")
        t_scores_data.append([d1, str(s1), d2, str(s2)])

    t_scores = Table(t_scores_data, colWidths=[5.5*cm, 3*cm, 5.9*cm, 3*cm])
    t_scores.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ALIGN", (1, 1), (1, -1), "CENTER"),
        ("ALIGN", (3, 1), (3, -1), "CENTER"),
        ("PADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t_scores)
    story.append(Spacer(1, 0.3*cm))

    # 6. SHAP Explainability & Embedded Graph
    story.append(Paragraph("4. Explainable AI Insights (SHAP Attribution Analysis)", h2_style))
    story.append(Paragraph(
        "SHAP values quantify the exact positive (delay risk) and negative (protective) "
        "contributions of each feature toward the model output.",
        body_style
    ))
    story.append(Spacer(1, 0.15*cm))

    # Embed SHAP Waterfall Plot
    possible_plots = [
        os.path.join(Config.PLOTS_DIR, f"individual_shap_{screening.get('id', 0)}.png"),
        os.path.join(Config.PLOTS_DIR, "shap_waterfall_delayed.png" if is_delayed else "shap_waterfall_normal.png"),
        os.path.join(Config.PLOTS_DIR, "shap_summary.png")
    ]
    graph_embedded = False
    for p in possible_plots:
        if os.path.exists(p):
            try:
                story.append(Image(p, width=16.5*cm, height=7.5*cm))
                graph_embedded = True
                story.append(Spacer(1, 0.2*cm))
                break
            except Exception:
                pass

    # Top Contributing Factors Table
    if positive_contributions or negative_contributions:
        shap_rows = [["Risk Factors (Pushed Toward Delay)", "SHAP", "Protective Factors (Promoted Normal)", "SHAP"]]
        p_list = positive_contributions or []
        n_list = negative_contributions or []
        max_rows = max(len(p_list), len(n_list))
        for i in range(min(max_rows, 5)):
            pos_f = p_list[i]["feature"] if i < len(p_list) else ""
            pos_v = f"+{p_list[i]['shap_value']:.4f}" if i < len(p_list) else ""
            neg_f = n_list[i]["feature"] if i < len(n_list) else ""
            neg_v = f"{n_list[i]['shap_value']:.4f}" if i < len(n_list) else ""
            shap_rows.append([pos_f, pos_v, neg_f, neg_v])

        t_factors = Table(shap_rows, colWidths=[6.2*cm, 2.2*cm, 6.8*cm, 2.2*cm])
        t_factors.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 2.5),
        ]))
        story.append(t_factors)
        story.append(Spacer(1, 0.25*cm))

    # 5. AI-Based Personalized Therapy Suggestions
    if recommendations is None and screening:
        try:
            from database.database import get_recommendations_by_assessment
            if screening.get("id"):
                recommendations = get_recommendations_by_assessment(screening["id"])
            if not recommendations:
                from utils.ai_therapy_recommender import generate_ai_therapy_recommendations
                rec_res = generate_ai_therapy_recommendations(
                    assessment_data=screening,
                    prediction_result=screening.get("prediction"),
                    probability_delayed=screening.get("probability_delayed"),
                    shap_contributions=top_features,
                    child_age=child.get("age", 4.0)
                )
                recommendations = rec_res.get("recommendations", [])
                if domain_analysis is None:
                    domain_analysis = rec_res.get("developmental_analysis")
        except Exception:
            recommendations = []

    if domain_analysis is None and screening:
        try:
            from utils.developmental_domain_analysis import analyze_child_developmental_domains
            domain_analysis = analyze_child_developmental_domains(screening)
        except Exception:
            domain_analysis = None

    if recommendations:
        story.append(Paragraph("5. AI-Based Personalized Therapy Suggestions", h2_style))
        story.append(Paragraph(
            "Evidence-based therapeutic support recommendations formulated by analyzing milestone domain severity, "
            "questionnaire observations, and clinical priority rankings.",
            body_style
        ))
        story.append(Spacer(1, 0.15*cm))

        # Domain summary line if available
        if domain_analysis and "domains" in domain_analysis:
            dom_summary_cells = []
            for dkey, dval in list(domain_analysis["domains"].items())[:5]:
                d_score_str = f"{dval['score']:.1f}/10" if dval.get("score") is not None else "N/A"
                dom_summary_cells.append(f"<b>{dval['name']}:</b> {d_score_str} ({dval.get('status', 'N/A')})")
            story.append(Paragraph(" • " + " &nbsp;&nbsp;|&nbsp;&nbsp; • ".join(dom_summary_cells), disclaimer_style))
            story.append(Spacer(1, 0.2*cm))

        # Table of Ranked Recommendations
        rec_rows = [["Rank", "Therapy Support Category", "Clinical Rationale & Identified Concern", "Specialist Consultation"]]
        for rec in recommendations[:5]:
            rank_str = f"#{rec.get('recommendation_rank', rec.get('rank', 1))}"
            cat_str = Paragraph(f"<b>{rec.get('therapy_category') or rec.get('category')}</b>", body_style)
            reason_text = rec.get("recommendation_reason") or rec.get("reason", "")
            concern_text = rec.get("concern_identified") or rec.get("developmental_domain", "")
            rationale_p = Paragraph(f"<b>Focus:</b> {concern_text}<br/>{reason_text[:280]}...", body_style)
            prof_text = Paragraph(f"{rec.get('professional_to_consult') or rec.get('professional', 'Developmental Specialist')}", body_style)
            rec_rows.append([rank_str, cat_str, rationale_p, prof_text])

        t_recs = Table(rec_rows, colWidths=[1.4*cm, 4.4*cm, 7.8*cm, 3.8*cm])
        t_recs.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0fdfa")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("ALIGN", (0, 1), (0, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(t_recs)
        story.append(Spacer(1, 0.2*cm))

        # Disclaimer specific to AI-generated therapy suggestions (Step 11 requirement)
        story.append(Paragraph(
            "<i>AI-generated therapy suggestions are educational decision-support information based on screening observations. "
            "They are not a medical diagnosis or treatment prescription. Consult a qualified pediatrician or child-development "
            "professional before starting any therapy.</i>",
            disclaimer_style
        ))
        story.append(Spacer(1, 0.2*cm))

    # 7. Medical Disclaimer
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#cbd5e1"), spaceAfter=5))
    story.append(Paragraph(
        "<b>CLINICAL DISCLAIMER:</b> This report is generated by an Explainable Artificial Intelligence "
        "decision-support system intended exclusively for developmental screening and early risk identification. "
        "It does <b>NOT</b> constitute a medical diagnosis, clinical diagnosis, or treatment prescription. "
        "Formal developmental assessments must be conducted by certified pediatricians, child psychologists, "
        "or speech and occupational therapy clinicians.",
        disclaimer_style
    ))

    # Build PDF with dynamic NumberedCanvas for headers, footers & page numbers
    canvas_factory = NumberedCanvas()
    doc.build(story, canvasmaker=canvas_factory)

    return pdf_path
