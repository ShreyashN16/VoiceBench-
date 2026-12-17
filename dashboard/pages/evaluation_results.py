"""Evaluations — Guided Deterministic Quality Measurement & History."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from backend.database.db import DatabaseManager
from backend.evaluator.cer import compute_cer
from backend.evaluator.extraction import evaluate_structured_extraction
from backend.evaluator.wer import compute_wer_details
from backend.models.schemas import EvaluationRunRequest
from backend.services.evaluation_service import evaluate_trace, run_evaluations
from dashboard.components.kpi_cards import fmt_pct, render_kpi_card
from dashboard.components.ui import render_empty_state, render_page_header, render_section_header


def render_evaluation_results(db: DatabaseManager) -> None:
    render_page_header(
        "Evaluations",
        "Run deterministic quality checks (WER, CER, exact-match field accuracy, required-field completeness, and outcome/state verification).",
    )

    st.info(
        "All metrics here are deterministic checks against ground-truth inputs — not semantic LLM-as-judge scores. "
        "VoiceBench does not invent scores for empathy, hallucination, or policy compliance. Without a reference transcript, WER/CER remain 'Not measured'."
    )

    traces = db.list_traces(limit=2000)
    if not traces:
        render_empty_state("No traces available", "Upload traces in Data Ingestion before running evaluations.")
        return

    # Guided Evaluation Workflow
    render_section_header("Run Deterministic Call Evaluation", "Step-by-step workflow")

    call_ids = [t.call_id for t in traces]
    default_id = st.session_state.get("selected_call_id")
    default_idx = call_ids.index(default_id) if default_id in call_ids else 0
    selected_call_id = st.selectbox("Step 1 · Select Call Trace", call_ids, index=default_idx, key="eval_step1_call")
    trace = db.get_trace(selected_call_id)
    if trace is None:
        st.error("Selected trace not found.")
        return

    observed_hyp = " ".join(
        (ev.output_text or "").strip()
        for ev in trace.events
        if ev.event_type.value == "stt_completed" and (ev.output_text or "").strip()
    )

    c_tr1, c_tr2 = st.columns(2)
    with c_tr1:
        ref_input = st.text_area(
            "Step 2 · Human Reference Transcript (optional; required for WER/CER)",
            value=trace.reference_transcript or "",
            height=90,
            key=f"eval_ref_{trace.call_id}",
            placeholder="Leave empty to keep WER/CER as Not measured",
        )
    with c_tr2:
        st.text_area(
            "Observed STT Transcript from Trace (Read-only Hypothesis)",
            value=observed_hyp or "(No STT output recorded in trace)",
            height=90,
            disabled=True,
            key=f"eval_hyp_{trace.call_id}",
        )

    c_f1, c_f2 = st.columns(2)
    with c_f1:
        exp_fields_default = json.dumps(trace.expected_fields or {}, indent=2, ensure_ascii=False)
        exp_fields_str = st.text_area(
            "Step 3 · Expected Extracted Fields (JSON)",
            value=exp_fields_default,
            height=105,
            key=f"eval_exp_f_{trace.call_id}",
        )
    with c_f2:
        req_fields_default = ", ".join(trace.required_fields or [])
        req_fields_str = st.text_input(
            "Step 4 · Required Fields (comma-separated)",
            value=req_fields_default,
            key=f"eval_req_f_{trace.call_id}",
            placeholder="e.g. intent, ward, time",
        )
        s_o1, s_o2 = st.columns(2)
        with s_o1:
            exp_outcome_str = st.text_input(
                "Step 5 · Expected Task Outcome",
                value=trace.expected_outcome or "",
                key=f"eval_exp_out_{trace.call_id}",
            )
        with s_o2:
            exp_state_str = st.text_input(
                "Step 6 · Expected Conversation State",
                value=trace.expected_state or "",
                key=f"eval_exp_st_{trace.call_id}",
            )

    run_col1, run_col2, _ = st.columns([1.3, 1.5, 2.2])
    with run_col1:
        run_single = st.button("Step 7 · Run & Save Evaluation", type="primary", use_container_width=True, key="eval_run_single_btn")
    with run_col2:
        run_all = st.button("Re-run All Traces (Default Ground Truth)", use_container_width=True, key="eval_run_all_btn")

    if run_all:
        res_all = run_evaluations(db, EvaluationRunRequest())
        st.success(f"Re-evaluated {len(res_all)} traces deterministically and persisted to SQLite.")

    if run_single:
        try:
            exp_dict = json.loads(exp_fields_str) if exp_fields_str.strip() else None
            if exp_dict is not None and not isinstance(exp_dict, dict):
                st.error("Expected Extracted Fields must be a JSON object.")
                return
        except json.JSONDecodeError as exc:
            st.error(f"Invalid JSON in Expected Fields: {exc.msg}")
            return

        req_list = [x.strip() for x in req_fields_str.split(",") if x.strip()] if req_fields_str.strip() else None
        analysis = evaluate_trace(
            trace,
            reference_transcript_override=ref_input.strip() or None,
            expected_fields_override=exp_dict,
            required_fields_override=req_list,
            expected_outcome_override=exp_outcome_str.strip() or None,
            expected_state_override=exp_state_str.strip() or None,
        )
        db.save_evaluation(analysis.evaluation)
        st.session_state["last_single_eval"] = analysis.evaluation
        st.success(f"Evaluated and saved metrics for `{trace.call_id}`.")

    # Step 8: Display results for the selected call (latest saved or just-run)
    current_eval = st.session_state.get("last_single_eval")
    if current_eval is None or current_eval.call_id != trace.call_id:
        current_eval = db.get_evaluation(trace.call_id)

    if current_eval is not None:
        render_section_header(f"Step 8 · Evaluation Results — {current_eval.call_id}")
        wer_det = compute_wer_details(ref_input.strip() or trace.reference_transcript, observed_hyp or None)
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        with k1:
            render_kpi_card(
                "WER",
                fmt_pct(current_eval.wer, "Not measured"),
                f"S:{wer_det.substitutions} D:{wer_det.deletions} I:{wer_det.insertions}" if wer_det else "No reference transcript",
                tooltip="Word Error Rate = (Substitutions + Deletions + Insertions) / Reference Words after Unicode NFC normalization.",
            )
        with k2:
            render_kpi_card(
                "CER",
                fmt_pct(current_eval.cer, "Not measured"),
                "Character edit rate",
                tooltip="Character-level Levenshtein distance / normalized reference character count.",
            )
        with k3:
            render_kpi_card(
                "Field Exact Match",
                fmt_pct(current_eval.field_exact_match_accuracy, "Not measured"),
                "Deterministic string match",
                tooltip="Exact-match ratio across expected_fields after lowercase + whitespace normalization (not semantic similarity).",
            )
        with k4:
            render_kpi_card(
                "Required Fields",
                fmt_pct(current_eval.required_field_completeness, "Not measured"),
                "Non-empty presence check",
                tooltip="Fraction of required_fields present and non-empty in extracted_fields metadata.",
            )
        with k5:
            tc_lbl = "Passed" if current_eval.task_completed is True else ("Failed" if current_eval.task_completed is False else "Not measured")
            tc_kind = "ok" if current_eval.task_completed is True else ("err" if current_eval.task_completed is False else "neutral")
            render_kpi_card(
                "Task Completion",
                tc_lbl,
                f"Score: {fmt_pct(current_eval.task_completion_score, 'N/A')}",
                tc_lbl,
                tc_kind,
                tooltip="Deterministic match of expected_outcome and expected_state against event metadata.",
            )
        with k6:
            render_kpi_card(
                "Error Event Rate",
                fmt_pct(current_eval.error_rate),
                f"{current_eval.error_count} errors · {current_eval.turn_count} turns · {current_eval.interruption_count} barge-ins",
                tooltip="error_count / total_ordered_events.",
            )
        if current_eval.notes:
            for note in current_eval.notes:
                st.caption(f"Note: {note}")

    # Step 9: Persisted Evaluation History
    render_section_header("Step 9 · Persisted Evaluation History")
    evals = db.list_evaluations()
    if not evals:
        render_empty_state("No evaluations recorded", "Click 'Run & Save Evaluation' above.")
        return

    f_ver = st.selectbox("Filter History by Version", ["All"] + sorted({e.agent_version for e in evals}), key="eval_hist_ver")
    hist_evals = [e for e in evals if f_ver == "All" or e.agent_version == f_ver]
    rows = [
        {
            "call_id": e.call_id,
            "agent_version": e.agent_version,
            "language": e.conversation_language,
            "wer": fmt_pct(e.wer, "Not measured"),
            "cer": fmt_pct(e.cer, "Not measured"),
            "field_exact_match": fmt_pct(e.field_exact_match_accuracy, "Not measured"),
            "required_completeness": fmt_pct(e.required_field_completeness, "Not measured"),
            "task_completed": "Yes" if e.task_completed is True else ("No" if e.task_completed is False else "Not measured"),
            "turns": e.turn_count,
            "interruptions": e.interruption_count,
            "error_rate": fmt_pct(e.error_rate),
            "evaluated_at": e.evaluated_at.isoformat() if e.evaluated_at else "—",
        }
        for e in hist_evals
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Ad-hoc Quick Deterministic Calculator
    with st.expander("Ad-Hoc Transcript & Extraction Metric Calculator (Does Not Modify DB)"):
        a1, a2 = st.columns(2)
        with a1:
            ah_ref = st.text_area("Reference Transcript", value="मेरे वार्ड में सुबह से पानी नहीं आ रहा है", key="ah_ref")
            ah_exp = st.text_area("Expected Fields (JSON)", value='{"intent": "water_complaint", "issue": "no_water"}', key="ah_exp")
        with a2:
            ah_hyp = st.text_area("Hypothesis Transcript", value="मेरे वार्ड में सुबह से पानी आ रहा है", key="ah_hyp")
            ah_act = st.text_area("Actual Fields (JSON)", value='{"intent": "water_complaint"}', key="ah_act")
        if st.button("Compute Ad-Hoc Metrics", key="ah_run_btn"):
            w_res = compute_wer_details(ah_ref, ah_hyp)
            c_val = compute_cer(ah_ref, ah_hyp)
            try:
                ed = json.loads(ah_exp) if ah_exp.strip() else {}
                ad = json.loads(ah_act) if ah_act.strip() else {}
                ex_res = evaluate_structured_extraction(ed, ad)
                st.write(
                    f"**WER:** {fmt_pct(w_res.wer if w_res else None, 'Not measured')} | "
                    f"**CER:** {fmt_pct(c_val, 'Not measured')} | "
                    f"**Field Exact Match:** {fmt_pct(ex_res.exact_match_accuracy, 'Not measured')} | "
                    f"**Required Completeness:** {fmt_pct(ex_res.required_completeness, 'Not measured')}"
                )
            except json.JSONDecodeError as exc:
                st.error(f"Invalid JSON: {exc.msg}")
