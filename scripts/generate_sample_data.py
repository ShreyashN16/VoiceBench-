"""Deterministic generator for synthetic sample traces, multilingual golden dataset, and sample WAV recordings.

All generated data is explicitly marked synthetic (`is_synthetic=True`) and is
intended solely for deterministic benchmarking and demonstration.
"""

from __future__ import annotations

import json
import math
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
AUDIO_DIR = DATA_DIR / "sample_audio"


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def _build_trace(
    call_id: str,
    session_id: str,
    start_dt: datetime,
    lang: str,
    version: str,
    scenario: str,
    user_text: str,
    ai_text: str,
    stt_ms: float | None = 310.0,
    llm_ttft_ms: float | None = 190.0,
    llm_ms: float | None = 680.0,
    tts_ttfa_ms: float | None = 140.0,
    tts_ms: float | None = 420.0,
    reference_transcript: str | None = None,
    expected_fields: dict[str, Any] | None = None,
    required_fields: list[str] | None = None,
    actual_fields: dict[str, Any] | None = None,
    expected_outcome: str | None = "task_completed",
    observed_outcome: str | None = "task_completed",
    expected_state: str | None = "closed",
    observed_state: str | None = "closed",
    include_interruption: bool = False,
    tts_status: str = "ok",
    llm_status: str = "ok",
    drop_llm_completed: bool = False,
    drop_tts_completed: bool = False,
    drop_call_ended: bool = False,
    out_of_order: bool = False,
    unexpected_end: bool = False,
) -> dict[str, Any]:
    t = start_dt
    events: list[dict[str, Any]] = [
        {
            "event_id": f"{call_id}_e1",
            "event_type": "call_started",
            "timestamp": _iso(t),
            "duration_ms": 0.0,
            "provider": "twilio-sip",
            "input_text": None,
            "output_text": None,
            "metadata": {"synthetic": True, "scenario": scenario},
            "status": "ok",
        }
    ]
    t += timedelta(milliseconds=400)
    events.append(
        {
            "event_id": f"{call_id}_e2",
            "event_type": "speech_detected",
            "timestamp": _iso(t),
            "duration_ms": 1450.0,
            "provider": "silero-vad",
            "input_text": None,
            "output_text": None,
            "metadata": {"vad_confidence": 0.96},
            "status": "ok",
        }
    )

    t += timedelta(milliseconds=int(stt_ms or 300))
    events.append(
        {
            "event_id": f"{call_id}_e3",
            "event_type": "stt_completed",
            "timestamp": _iso(t),
            "duration_ms": stt_ms,
            "provider": "deepgram-nova-2-sim",
            "input_text": None,
            "output_text": user_text,
            "metadata": {"language": lang, "extracted_fields": actual_fields or {}},
            "status": "ok",
        }
    )

    if include_interruption:
        t += timedelta(milliseconds=120)
        events.append(
            {
                "event_id": f"{call_id}_e_int",
                "event_type": "user_interrupted",
                "timestamp": _iso(t),
                "duration_ms": 80.0,
                "provider": "silero-vad",
                "input_text": None,
                "output_text": None,
                "metadata": {"barge_in_offset_ms": 220},
                "status": "ok",
            }
        )

    t += timedelta(milliseconds=50)
    events.append(
        {
            "event_id": f"{call_id}_e4",
            "event_type": "llm_started",
            "timestamp": _iso(t),
            "duration_ms": None,
            "provider": "gpt-4o-mini-sim",
            "input_text": user_text,
            "output_text": None,
            "metadata": {"ttft_ms": llm_ttft_ms} if llm_ttft_ms is not None else {},
            "status": "ok",
        }
    )

    if not drop_llm_completed:
        t += timedelta(milliseconds=int(llm_ms or 600))
        events.append(
            {
                "event_id": f"{call_id}_e5",
                "event_type": "llm_completed",
                "timestamp": _iso(t),
                "duration_ms": llm_ms,
                "provider": "gpt-4o-mini-sim",
                "input_text": user_text,
                "output_text": ai_text,
                "metadata": {
                    "ttft_ms": llm_ttft_ms,
                    "task_outcome": observed_outcome,
                    "conversation_state": observed_state,
                    "extracted_fields": actual_fields or {},
                },
                "status": llm_status,
            }
        )

    if not drop_llm_completed and llm_status == "ok":
        t += timedelta(milliseconds=30)
        events.append(
            {
                "event_id": f"{call_id}_e6",
                "event_type": "tts_started",
                "timestamp": _iso(t),
                "duration_ms": None,
                "provider": "cartesia-sonic-sim",
                "input_text": ai_text,
                "output_text": None,
                "metadata": {"ttfa_ms": tts_ttfa_ms} if tts_ttfa_ms is not None else {},
                "status": "ok",
            }
        )

        if not drop_tts_completed:
            t += timedelta(milliseconds=int(tts_ms or 400))
            events.append(
                {
                    "event_id": f"{call_id}_e7",
                    "event_type": "tts_completed",
                    "timestamp": _iso(t),
                    "duration_ms": tts_ms,
                    "provider": "cartesia-sonic-sim",
                    "input_text": ai_text,
                    "output_text": None if tts_status == "ok" else "TTS synthesis timeout",
                    "metadata": {"ttfa_ms": tts_ttfa_ms} if tts_ttfa_ms is not None else {},
                    "status": tts_status,
                }
            )
            if tts_status != "ok":
                events.append(
                    {
                        "event_id": f"{call_id}_e_err",
                        "event_type": "error",
                        "timestamp": _iso(t + timedelta(milliseconds=10)),
                        "duration_ms": None,
                        "provider": "cartesia-sonic-sim",
                        "input_text": None,
                        "output_text": "TTS synthesis timed out after 3200ms",
                        "metadata": {"stage": "tts"},
                        "status": "timeout",
                    }
                )

    if out_of_order and len(events) >= 5:
        events[3], events[4] = events[4], events[3]

    if not drop_call_ended:
        t += timedelta(milliseconds=500)
        events.append(
            {
                "event_id": f"{call_id}_e8",
                "event_type": "call_ended",
                "timestamp": _iso(t),
                "duration_ms": None,
                "provider": "twilio-sip",
                "input_text": None,
                "output_text": None,
                "metadata": {
                    "end_reason": "unexpected_disconnect" if unexpected_end else "normal",
                },
                "status": "error" if unexpected_end else "ok",
            }
        )

    return {
        "call_id": call_id,
        "session_id": session_id,
        "timestamp": _iso(start_dt),
        "conversation_language": lang,
        "agent_version": version,
        "events": events,
        "reference_transcript": reference_transcript,
        "expected_fields": expected_fields,
        "required_fields": required_fields,
        "expected_outcome": expected_outcome,
        "expected_state": expected_state,
        "scenario": scenario,
        "is_synthetic": True,
    }


def generate_golden_dataset() -> list[dict[str, Any]]:
    """Generate 16 synthetic multilingual test cases (EN, HI, MR, Hinglish)."""
    base = datetime(2026, 12, 10, 9, 0, 0, tzinfo=timezone.utc)
    specs = [
        # 4 English
        ("gd_en_01", "en", "appointment_booking", "Book a dental checkup for tomorrow at 10 AM", {"intent": "book_appointment", "service": "dental checkup", "time": "10:00"}, ["intent", "service", "time"], "appointment_booked", "confirmed"),
        ("gd_en_02", "en", "order_status", "Where is my order number 84920", {"intent": "order_status", "order_id": "84920"}, ["intent", "order_id"], "status_provided", "closed"),
        ("gd_en_03", "en", "billing_dispute", "I was charged twice for my monthly internet plan", {"intent": "billing_dispute", "issue": "double_charge"}, ["intent", "issue"], "ticket_created", "escalated"),
        ("gd_en_04", "en", "flight_rebooking", "Move my Pune to Delhi flight to Friday evening", {"intent": "rebook_flight", "origin": "Pune", "destination": "Delhi"}, ["intent", "origin", "destination"], "flight_rebooked", "confirmed"),
        # 4 Hindi
        ("gd_hi_01", "hi", "water_complaint", "मेरे वार्ड में सुबह से पानी नहीं आ रहा है", {"intent": "water_complaint", "issue": "no_water"}, ["intent", "issue"], "complaint_registered", "closed"),
        ("gd_hi_02", "hi", "clinic_booking", "कल शाम पांच बजे डॉक्टर शर्मा का अपॉइंटमेंट बुक करें", {"intent": "book_appointment", "doctor": "शर्मा", "time": "17:00"}, ["intent", "doctor"], "appointment_booked", "confirmed"),
        ("gd_hi_03", "hi", "kyc_verification", "मेरा केवाईसी अपडेट अभी तक पूरा नहीं हुआ है", {"intent": "kyc_status", "status": "pending"}, ["intent"], "status_provided", "closed"),
        ("gd_hi_04", "hi", "electricity_outage", "बिजली का बिल दो बार कट गया है कृपया जांच करें", {"intent": "billing_dispute", "utility": "electricity"}, ["intent", "utility"], "ticket_created", "closed"),
        # 4 Marathi
        ("gd_mr_01", "mr", "municipal_water", "कोथरूड भागात आज सकाळपासून पाणीपुरवठा बंद आहे", {"intent": "water_complaint", "area": "कोथरूड"}, ["intent", "area"], "complaint_registered", "closed"),
        ("gd_mr_02", "mr", "bus_pass_renewal", "माझा मासिक बस पास नूतनीकरण करायचा आहे", {"intent": "pass_renewal", "pass_type": "monthly_bus"}, ["intent", "pass_type"], "renewal_initiated", "confirmed"),
        ("gd_mr_03", "mr", "lab_report", "माझ्या रक्त तपासणीचा अहवाल कधी मिळेल", {"intent": "lab_report_status", "test": "blood"}, ["intent"], "status_provided", "closed"),
        ("gd_mr_04", "mr", "property_tax", "पुणे महापालिकेचा मालमत्ता कर ऑनलाइन कसा भरायचा", {"intent": "tax_payment_help", "city": "पुणे"}, ["intent", "city"], "guidance_provided", "closed"),
        # 4 Hinglish
        ("gd_hl_01", "hinglish", "delivery_reschedule", "Mera parcel kal morning ten AM ko reschedule kar do", {"intent": "reschedule_delivery", "slot": "10:00"}, ["intent", "slot"], "delivery_rescheduled", "confirmed"),
        ("gd_hl_02", "hinglish", "upi_refund", "UPI payment fail ho gaya par account se paisa kat gaya", {"intent": "payment_refund", "method": "UPI"}, ["intent", "method"], "refund_initiated", "closed"),
        ("gd_hl_03", "hinglish", "sim_porting", "Mujhe apna prepaid number postpaid mein convert karna hai", {"intent": "plan_migration", "target": "postpaid"}, ["intent", "target"], "migration_started", "confirmed"),
        ("gd_hl_04", "hinglish", "broadband_speed", "WiFi speed bahut slow chal rahi hai router restart kiya", {"intent": "tech_support", "issue": "slow_speed"}, ["intent", "issue"], "ticket_created", "escalated"),
    ]

    cases: list[dict[str, Any]] = []
    for idx, (tid, lang, scenario, ref, exp_fields, req_fields, outcome, state) in enumerate(specs):
        dt = base + timedelta(hours=idx)
        # v1.2.0 has slightly higher WER on a few cases and slower LLM
        noisy_user = ref if idx % 4 != 1 else ref.replace(ref.split()[0], "um " + ref.split()[0]) + "uh"
        v1_fields = dict(exp_fields) if idx % 5 != 2 else {k: v for k, v in list(exp_fields.items())[:-1]}
        v1_outcome = outcome if idx % 6 != 3 else "failed"

        v1_trace = _build_trace(
            call_id=f"{tid}_v1",
            session_id=f"sess_{tid}_v1",
            start_dt=dt,
            lang=lang,
            version="v1.2.0",
            scenario=scenario,
            user_text=noisy_user,
            ai_text=f"[{lang}] Processed {scenario}",
            stt_ms=420.0 + (idx % 3) * 140.0,
            llm_ttft_ms=290.0 + (idx % 4) * 70.0,
            llm_ms=1150.0 + (idx % 4) * 280.0,
            tts_ttfa_ms=190.0,
            tts_ms=520.0,
            reference_transcript=ref,
            expected_fields=exp_fields,
            required_fields=req_fields,
            actual_fields=v1_fields,
            expected_outcome=outcome,
            observed_outcome=v1_outcome,
            expected_state=state,
            observed_state=state,
        )

        # v1.3.0 improves WER, extraction, and LLM latency (with 1 intentional regression on idx==14)
        v2_llm_ms = 620.0 + (idx % 3) * 110.0
        v2_user = ref
        if idx == 14:
            v2_llm_ms = 2750.0  # Intentional latency regression on sim_porting
        v2_trace = _build_trace(
            call_id=f"{tid}_v2",
            session_id=f"sess_{tid}_v2",
            start_dt=dt + timedelta(days=1),
            lang=lang,
            version="v1.3.0",
            scenario=scenario,
            user_text=v2_user,
            ai_text=f"[{lang}] Completed {scenario}",
            stt_ms=260.0 + (idx % 3) * 60.0,
            llm_ttft_ms=145.0 + (idx % 3) * 35.0,
            llm_ms=v2_llm_ms,
            tts_ttfa_ms=120.0,
            tts_ms=360.0,
            reference_transcript=ref,
            expected_fields=exp_fields,
            required_fields=req_fields,
            actual_fields=dict(exp_fields),
            expected_outcome=outcome,
            observed_outcome=outcome,
            expected_state=state,
            observed_state=state,
        )

        cases.append(
            {
                "test_id": tid,
                "language": lang,
                "scenario": scenario,
                "reference_transcript": ref,
                "expected_extracted_fields": exp_fields,
                "required_fields": req_fields,
                "expected_task_outcome": outcome,
                "expected_conversation_state": state,
                "v1_trace": v1_trace,
                "v2_trace": v2_trace,
            }
        )
    return cases


def generate_sample_traces() -> list[dict[str, Any]]:
    """Generate 18 synthetic traces covering all 10 required scenarios."""
    base = datetime(2026, 12, 14, 8, 0, 0, tzinfo=timezone.utc)
    traces = [
        # 1. Successful conversation (EN)
        _build_trace(
            "call_syn_001", "sess_001", base, "en", "v1.3.0", "successful_conversation",
            "Book a dental checkup for tomorrow at 10 AM",
            "Your dental checkup is booked for tomorrow at 10:00 AM.",
            stt_ms=240.0, llm_ttft_ms=130.0, llm_ms=590.0, tts_ttfa_ms=110.0, tts_ms=340.0,
            reference_transcript="Book a dental checkup for tomorrow at 10 AM",
            expected_fields={"intent": "book_appointment", "time": "10:00"},
            actual_fields={"intent": "book_appointment", "time": "10:00"},
            expected_outcome="appointment_booked", observed_outcome="appointment_booked",
        ),
        # 2. Slow STT
        _build_trace(
            "call_syn_002", "sess_002", base + timedelta(minutes=12), "en", "v1.2.0", "slow_stt",
            "Check my savings account balance please",
            "Your current savings balance is forty-two thousand rupees.",
            stt_ms=1850.0, llm_ttft_ms=180.0, llm_ms=640.0, tts_ttfa_ms=135.0, tts_ms=390.0,
            reference_transcript="Check my savings account balance please",
            expected_fields={"intent": "check_balance"}, actual_fields={"intent": "check_balance"},
            expected_outcome="balance_shared", observed_outcome="balance_shared",
        ),
        # 3. Slow LLM
        _build_trace(
            "call_syn_003", "sess_003", base + timedelta(minutes=24), "en", "v1.2.0", "slow_llm",
            "Explain my last three credit card statement charges",
            "Here is a breakdown of your last three credit card transactions.",
            stt_ms=290.0, llm_ttft_ms=920.0, llm_ms=3240.0, tts_ttfa_ms=150.0, tts_ms=480.0,
            reference_transcript="Explain my last three credit card statement charges",
            expected_fields={"intent": "statement_inquiry"}, actual_fields={"intent": "statement_inquiry"},
            expected_outcome="explained", observed_outcome="explained",
        ),
        # 4. TTS timeout
        _build_trace(
            "call_syn_004", "sess_004", base + timedelta(minutes=36), "en", "v1.2.0", "tts_timeout",
            "Confirm my flight departure gate",
            "Your flight departs from Gate 14B.",
            stt_ms=270.0, llm_ttft_ms=160.0, llm_ms=540.0, tts_ttfa_ms=None, tts_ms=3200.0,
            tts_status="timeout",
            reference_transcript="Confirm my flight departure gate",
            expected_fields={"intent": "gate_check"}, actual_fields={"intent": "gate_check"},
            expected_outcome="gate_confirmed", observed_outcome="gate_confirmed",
        ),
        # 5. User interruption
        _build_trace(
            "call_syn_005", "sess_005", base + timedelta(minutes=48), "en", "v1.3.0", "user_interruption",
            "Wait cancel that and book for Friday instead",
            "Got it, I have updated your booking to Friday.",
            stt_ms=250.0, llm_ttft_ms=140.0, llm_ms=610.0, tts_ttfa_ms=115.0, tts_ms=330.0,
            include_interruption=True,
            reference_transcript="Wait cancel that and book for Friday instead",
            expected_fields={"intent": "reschedule", "day": "Friday"},
            actual_fields={"intent": "reschedule", "day": "Friday"},
            expected_outcome="rescheduled", observed_outcome="rescheduled",
        ),
        # 6. Incorrect transcription (high WER)
        _build_trace(
            "call_syn_006", "sess_006", base + timedelta(minutes=60), "hinglish", "v1.2.0", "incorrect_transcription",
            "Mera parcel kal morning ten aim ko re schedule kar do",
            "Could you please repeat the delivery date?",
            stt_ms=410.0, llm_ttft_ms=210.0, llm_ms=720.0, tts_ttfa_ms=140.0, tts_ms=380.0,
            reference_transcript="Mera parcel kal morning ten AM ko reschedule kar do",
            expected_fields={"intent": "reschedule_delivery", "slot": "10:00"},
            actual_fields={"intent": "unknown"},
            expected_outcome="delivery_rescheduled", observed_outcome="clarification_requested",
        ),
        # 7. Missing event (missing llm_completed)
        _build_trace(
            "call_syn_007", "sess_007", base + timedelta(minutes=72), "en", "v1.2.0", "missing_event",
            "Transfer me to claims support",
            "",
            stt_ms=300.0, llm_ttft_ms=180.0, llm_ms=None,
            drop_llm_completed=True,
            reference_transcript="Transfer me to claims support",
            expected_fields={"intent": "transfer"}, actual_fields={},
            expected_outcome="transferred", observed_outcome=None,
        ),
        # 8. Incomplete task
        _build_trace(
            "call_syn_008", "sess_008", base + timedelta(minutes=84), "hi", "v1.3.0", "incomplete_task",
            "मेरे वार्ड में सुबह से पानी नहीं आ रहा है",
            "कृपया अपना वार्ड नंबर बताएं।",
            stt_ms=310.0, llm_ttft_ms=150.0, llm_ms=680.0, tts_ttfa_ms=130.0, tts_ms=410.0,
            reference_transcript="मेरे वार्ड में सुबह से पानी नहीं आ रहा है",
            expected_fields={"intent": "water_complaint", "ward": "12"},
            required_fields=["intent", "ward"],
            actual_fields={"intent": "water_complaint"},
            expected_outcome="complaint_registered", observed_outcome="pending_ward_number",
            expected_state="closed", observed_state="awaiting_input",
        ),
        # 9. Multilingual Hindi success
        _build_trace(
            "call_syn_009", "sess_009", base + timedelta(minutes=96), "hi", "v1.3.0", "multilingual_hindi",
            "कल शाम पांच बजे डॉक्टर शर्मा का अपॉइंटमेंट बुक करें",
            "डॉक्टर शर्मा के साथ कल शाम 5 बजे आपका अपॉइंटमेंट बुक हो गया है।",
            stt_ms=280.0, llm_ttft_ms=145.0, llm_ms=650.0, tts_ttfa_ms=125.0, tts_ms=400.0,
            reference_transcript="कल शाम पांच बजे डॉक्टर शर्मा का अपॉइंटमेंट बुक करें",
            expected_fields={"intent": "book_appointment", "doctor": "शर्मा"},
            actual_fields={"intent": "book_appointment", "doctor": "शर्मा"},
            expected_outcome="appointment_booked", observed_outcome="appointment_booked",
        ),
        # 10. Multilingual Marathi success
        _build_trace(
            "call_syn_010", "sess_010", base + timedelta(minutes=108), "mr", "v1.3.0", "multilingual_marathi",
            "कोथरूड भागात आज सकाळपासून पाणीपुरवठा बंद आहे",
            "कोथरूड विभागासाठी तुमची पाणीपुरवठा तक्रार नोंदवली आहे.",
            stt_ms=295.0, llm_ttft_ms=155.0, llm_ms=690.0, tts_ttfa_ms=130.0, tts_ms=420.0,
            reference_transcript="कोथरूड भागात आज सकाळपासून पाणीपुरवठा बंद आहे",
            expected_fields={"intent": "water_complaint", "area": "कोथरूड"},
            actual_fields={"intent": "water_complaint", "area": "कोथरूड"},
            expected_outcome="complaint_registered", observed_outcome="complaint_registered",
        ),
        # 11. Multilingual Hinglish success
        _build_trace(
            "call_syn_011", "sess_011", base + timedelta(minutes=120), "hinglish", "v1.3.0", "multilingual_hinglish",
            "UPI payment fail ho gaya par account se paisa kat gaya",
            "Aapki UPI refund request register ho gayi hai.",
            stt_ms=275.0, llm_ttft_ms=140.0, llm_ms=610.0, tts_ttfa_ms=120.0, tts_ms=370.0,
            reference_transcript="UPI payment fail ho gaya par account se paisa kat gaya",
            expected_fields={"intent": "payment_refund", "method": "UPI"},
            actual_fields={"intent": "payment_refund", "method": "UPI"},
            expected_outcome="refund_initiated", observed_outcome="refund_initiated",
        ),
        # 12. Unexpected call termination (missing call_ended)
        _build_trace(
            "call_syn_012", "sess_012", base + timedelta(minutes=132), "en", "v1.2.0", "unexpected_termination",
            "Hello can you hear me",
            "Yes I can hear you clearly, how can I help?",
            stt_ms=260.0, llm_ttft_ms=170.0, llm_ms=520.0, tts_ttfa_ms=130.0, tts_ms=310.0,
            drop_call_ended=True,
            reference_transcript="Hello can you hear me",
            expected_fields={"intent": "greeting"}, actual_fields={"intent": "greeting"},
            expected_outcome="assisted", observed_outcome="assisted",
        ),
        # 13. Out-of-order events
        _build_trace(
            "call_syn_013", "sess_013", base + timedelta(minutes=144), "en", "v1.2.0", "out_of_order_events",
            "Update my shipping address to Baner Pune",
            "Your shipping address has been updated to Baner, Pune.",
            stt_ms=290.0, llm_ttft_ms=165.0, llm_ms=630.0, tts_ttfa_ms=130.0, tts_ms=380.0,
            out_of_order=True,
            reference_transcript="Update my shipping address to Baner Pune",
            expected_fields={"intent": "update_address", "city": "Pune"},
            actual_fields={"intent": "update_address", "city": "Pune"},
            expected_outcome="address_updated", observed_outcome="address_updated",
        ),
        # 14. LLM timeout
        _build_trace(
            "call_syn_014", "sess_014", base + timedelta(minutes=156), "en", "v1.2.0", "llm_timeout",
            "Summarize my annual insurance policy exclusions",
            "",
            stt_ms=280.0, llm_ttft_ms=None, llm_ms=5000.0,
            llm_status="timeout",
            reference_transcript="Summarize my annual insurance policy exclusions",
            expected_fields={"intent": "policy_summary"}, actual_fields={},
            expected_outcome="summary_provided", observed_outcome=None,
        ),
        # 15. Missing audio completion (tts_started without tts_completed)
        _build_trace(
            "call_syn_015", "sess_015", base + timedelta(minutes=168), "hinglish", "v1.3.0", "missing_audio_completion",
            "Mera broadband plan upgrade kar do",
            "Aapka broadband plan 300 Mbps par upgrade kar diya gaya hai.",
            stt_ms=250.0, llm_ttft_ms=135.0, llm_ms=570.0, tts_ttfa_ms=115.0, tts_ms=None,
            drop_tts_completed=True,
            reference_transcript="Mera broadband plan upgrade kar do",
            expected_fields={"intent": "upgrade_plan"}, actual_fields={"intent": "upgrade_plan"},
            expected_outcome="plan_upgraded", observed_outcome="plan_upgraded",
        ),
        # 16. Zero-latency cache hit test (tests 0.0 vs None)
        _build_trace(
            "call_syn_016", "sess_016", base + timedelta(minutes=180), "en", "v1.3.0", "cached_response",
            "What are your clinic hours",
            "Our clinic is open Monday to Saturday from 9 AM to 7 PM.",
            stt_ms=210.0, llm_ttft_ms=0.0, llm_ms=0.0, tts_ttfa_ms=85.0, tts_ms=290.0,
            reference_transcript="What are your clinic hours",
            expected_fields={"intent": "clinic_hours"}, actual_fields={"intent": "clinic_hours"},
            expected_outcome="hours_provided", observed_outcome="hours_provided",
        ),
        # 17. Unexpected disconnect with error status on call_ended
        _build_trace(
            "call_syn_017", "sess_017", base + timedelta(minutes=192), "mr", "v1.2.0", "unexpected_disconnect",
            "माझ्या रक्त तपासणीचा अहवाल कधी मिळेल",
            "तुमचा अहवाल आज संध्याकाळी उपलब्ध होईल.",
            stt_ms=340.0, llm_ttft_ms=190.0, llm_ms=710.0, tts_ttfa_ms=145.0, tts_ms=430.0,
            unexpected_end=True,
            reference_transcript="माझ्या रक्त तपासणीचा अहवाल कधी मिळेल",
            expected_fields={"intent": "lab_report_status"}, actual_fields={"intent": "lab_report_status"},
            expected_outcome="status_provided", observed_outcome="status_provided",
        ),
        # 18. Clean Marathi v1.3.0
        _build_trace(
            "call_syn_018", "sess_018", base + timedelta(minutes=204), "mr", "v1.3.0", "successful_marathi",
            "पुणे महापालिकेचा मालमत्ता कर ऑनलाइन कसा भरायचा",
            "तुम्ही पुणे महापालिकेच्या अधिकृत पोर्टलवरून कर भरू शकता.",
            stt_ms=265.0, llm_ttft_ms=140.0, llm_ms=640.0, tts_ttfa_ms=120.0, tts_ms=390.0,
            reference_transcript="पुणे महापालिकेचा मालमत्ता कर ऑनलाइन कसा भरायचा",
            expected_fields={"intent": "tax_payment_help", "city": "पुणे"},
            actual_fields={"intent": "tax_payment_help", "city": "पुणे"},
            expected_outcome="guidance_provided", observed_outcome="guidance_provided",
        ),
    ]
    return traces


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -1.0, 1.0)
    int16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())


def generate_sample_audio_files() -> None:
    """Create 2 deterministic synthetic WAV conversation recordings for Audio Studio demo."""
    sr = 16000
    rng = np.random.default_rng(42)

    def _speech_burst(dur_s: float, base_freq: float, amp: float) -> np.ndarray:
        t = np.linspace(0, dur_s, int(sr * dur_s), endpoint=False)
        env = 0.5 * (1 + np.sin(2 * math.pi * 3.5 * t)) * np.sin(math.pi * t / dur_s)
        sig = (
            0.6 * np.sin(2 * math.pi * base_freq * t)
            + 0.3 * np.sin(2 * math.pi * (base_freq * 2.1) * t)
            + 0.1 * np.sin(2 * math.pi * (base_freq * 3.2) * t)
        )
        return (amp * env * sig).astype(np.float32)

    def _silence(dur_s: float, noise_amp: float) -> np.ndarray:
        return (rng.normal(0.0, noise_amp, int(sr * dur_s))).astype(np.float32)

    # 1. Clean 2-turn appointment call (~8.2s)
    clean = np.concatenate([
        _silence(0.4, 0.002),
        _speech_burst(1.6, 155.0, 0.38),   # User turn 1
        _silence(0.65, 0.002),              # Normal AI response gap
        _speech_burst(2.0, 215.0, 0.35),   # AI turn 1
        _silence(0.55, 0.002),
        _speech_burst(1.2, 160.0, 0.36),   # User turn 2
        _silence(0.50, 0.002),
        _speech_burst(1.1, 220.0, 0.34),   # AI turn 2
        _silence(0.3, 0.002),
    ])
    _write_wav(AUDIO_DIR / "sample_clean_appointment_call.wav", clean, sr)

    # 2. Noisy call with dead air (2.6s), barge-in, and abrupt cutoff (~9.1s)
    noisy = np.concatenate([
        _silence(0.3, 0.035),
        _speech_burst(1.5, 145.0, 0.45),   # User turn 1
        _silence(2.6, 0.035),               # Dead air > 2.0s!
        _speech_burst(1.4, 210.0, 0.40),   # AI turn 1
        _silence(0.15, 0.035),
        _speech_burst(0.35, 165.0, 0.55),  # Short barge-in interruption
        _silence(0.5, 0.035),
        _speech_burst(2.3, 150.0, 0.42),   # Ends abruptly without trailing silence
    ])
    _write_wav(AUDIO_DIR / "sample_noisy_barge_in_call.wav", noisy, sr)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    golden = generate_golden_dataset()
    (DATA_DIR / "golden_dataset.json").write_text(
        json.dumps(golden, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    traces = generate_sample_traces()
    with (DATA_DIR / "sample_traces.jsonl").open("w", encoding="utf-8") as f:
        for tr in traces:
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")

    generate_sample_audio_files()
    print(f"Generated {len(traces)} sample traces, {len(golden)} golden cases, and 2 sample WAV files.")


if __name__ == "__main__":
    main()
