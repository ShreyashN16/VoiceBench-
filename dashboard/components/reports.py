"""Light-theme readable HTML & JSON report generators for exports."""

from __future__ import annotations

import html
from datetime import datetime, timezone

from backend.models.schemas import AudioAnalysisResult, VersionComparisonResult


def build_regression_html_report(res: VersionComparisonResult, is_synthetic: bool = True) -> str:
    """Generate a clean, printable light-theme HTML regression comparison report."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    syn_banner = (
        '<div class="banner"><strong>SYNTHETIC FIXTURE NOTICE:</strong> These results were computed against '
        'synthetic golden dataset fixtures (<code>is_synthetic=True</code>) and do not represent real production traffic.</div>'
        if is_synthetic
        else ""
    )

    def _fmt_pct(v: float | None) -> str:
        return f"{v * 100:.1f}%" if v is not None else "Not measured"

    def _fmt_ms(v: float | None) -> str:
        return f"{v:.0f} ms" if v is not None else "N/A"

    rows_html = []
    for c in res.cases:
        rows_html.append(
            f"""
            <tr>
              <td class="mono">{html.escape(c.test_id)}</td>
              <td>{html.escape(c.language)}</td>
              <td>{html.escape(c.scenario)}</td>
              <td class="mono">{_fmt_pct(c.baseline_wer)} → {_fmt_pct(c.candidate_wer)}</td>
              <td class="mono">{_fmt_pct(c.baseline_field_acc)} → {_fmt_pct(c.candidate_field_acc)}</td>
              <td class="mono">{_fmt_ms(c.baseline_e2e_ms)} → {_fmt_ms(c.candidate_e2e_ms)}</td>
              <td><span class="badge badge-{c.verdict}">{html.escape(c.verdict.upper())}</span></td>
            </tr>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>VoiceBench Regression Report — {html.escape(res.baseline.agent_version)} vs {html.escape(res.candidate.agent_version)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; color: #0F172A; background: #F8FAFC; margin: 32px auto; max-width: 1080px; padding: 0 20px; }}
  h1 {{ margin-bottom: 4px; font-size: 24px; }}
  .sub {{ color: #475569; font-size: 14px; margin-bottom: 20px; }}
  .banner {{ background: #EEF2FF; border: 1px solid #C7D2FE; color: #1E293B; padding: 12px 16px; border-radius: 8px; margin-bottom: 20px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .card {{ background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 14px; }}
  .card-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; font-weight: 600; }}
  .card-val {{ font-size: 20px; font-weight: 700; margin-top: 6px; }}
  table {{ width: 100%; border-collapse: collapse; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; overflow: hidden; font-size: 13px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #E2E8F0; text-align: left; }}
  th {{ background: #F1F5F9; font-weight: 600; color: #334155; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .badge-improved {{ background: #DCFCE7; color: #166534; }}
  .badge-regressed {{ background: #FEE2E2; color: #991B1B; }}
  .badge-unchanged {{ background: #F1F5F9; color: #475569; }}
  .badge-mixed {{ background: #FEF3C7; color: #92400E; }}
</style>
</head>
<body>
  <h1>VoiceBench Regression Comparison Report</h1>
  <div class="sub">Baseline: <strong>{html.escape(res.baseline.agent_version)}</strong> &nbsp;|&nbsp; Candidate: <strong>{html.escape(res.candidate.agent_version)}</strong> &nbsp;|&nbsp; Generated: {now}</div>
  {syn_banner}
  <div class="grid">
    <div class="card"><div class="card-label">Test Cases</div><div class="card-val">{res.baseline.case_count}</div></div>
    <div class="card"><div class="card-label">Mean WER (Base → Cand)</div><div class="card-val">{_fmt_pct(res.baseline.mean_wer)} → {_fmt_pct(res.candidate.mean_wer)}</div></div>
    <div class="card"><div class="card-label">Field Match (Base → Cand)</div><div class="card-val">{_fmt_pct(res.baseline.mean_field_accuracy)} → {_fmt_pct(res.candidate.mean_field_accuracy)}</div></div>
    <div class="card"><div class="card-label">Task Completion</div><div class="card-val">{_fmt_pct(res.baseline.task_completion_rate)} → {_fmt_pct(res.candidate.task_completion_rate)}</div></div>
    <div class="card"><div class="card-label">P50 E2E Latency</div><div class="card-val">{_fmt_ms(res.baseline.p50_e2e_latency_ms)} → {_fmt_ms(res.candidate.p50_e2e_latency_ms)}</div></div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Test Case</th><th>Lang</th><th>Scenario</th><th>WER</th><th>Field Match</th><th>E2E Latency</th><th>Verdict</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
</body>
</html>"""


def build_audio_html_report(
    res: AudioAnalysisResult,
    hypothesis: str | None = None,
    reference: str | None = None,
    asr_status: str = "Not run",
) -> str:
    """Generate a readable light-theme HTML report for Audio Lab diagnostics."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    wer_str = f"{res.evaluation.wer * 100:.2f}%" if res.evaluation.wer is not None else "Not measured (no reference transcript)"
    cer_str = f"{res.evaluation.cer * 100:.2f}%" if res.evaluation.cer is not None else "Not measured (no reference transcript)"
    notes_li = "".join(f"<li>{html.escape(n)}</li>" for n in res.analysis_notes)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>VoiceBench Audio Analysis Report — {html.escape(res.filename)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; color: #0F172A; background: #F8FAFC; margin: 32px auto; max-width: 960px; padding: 0 20px; }}
  h1 {{ font-size: 22px; margin-bottom: 4px; }}
  .sub {{ color: #475569; font-size: 13px; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .card {{ background: #FFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 12px 14px; }}
  .label {{ font-size: 11px; text-transform: uppercase; color: #64748B; font-weight: 600; }}
  .val {{ font-size: 18px; font-weight: 700; margin-top: 4px; }}
  .box {{ background: #FFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
  .warn {{ background: #FFFBEB; border: 1px solid #FDE68A; padding: 12px 16px; border-radius: 8px; font-size: 13px; margin-bottom: 16px; }}
</style>
</head>
<body>
  <h1>VoiceBench Audio Analysis Report</h1>
  <div class="sub">File: <strong>{html.escape(res.filename)}</strong> ({html.escape(res.format.upper())}) &nbsp;|&nbsp; Generated: {now}</div>
  <div class="warn">
    <strong>Evidence &amp; Scope Notice:</strong> Acoustic VAD segments are heuristic energy partitions, not speaker diarization.
    Automatic transcripts are unverified hypotheses. Raw audio signals do not prove downstream LLM latency or task completion.
  </div>
  <div class="grid">
    <div class="card"><div class="label">Acoustic Health</div><div class="val">{res.acoustic_health_score:.0f}/100</div></div>
    <div class="card"><div class="label">Duration</div><div class="val">{res.duration_ms / 1000:.2f} s</div></div>
    <div class="card"><div class="label">Sample Rate / Ch</div><div class="val">{res.sample_rate_hz} Hz · {res.channels}ch</div></div>
    <div class="card"><div class="label">Est. SNR</div><div class="val">{res.estimated_snr_db:.1f} dB</div></div>
    <div class="card"><div class="label">RMS / Peak</div><div class="val">{res.rms_dbfs:.1f} / {res.peak_dbfs:.1f} dBFS</div></div>
    <div class="card"><div class="label">Clipping Ratio</div><div class="val">{res.clipping_ratio * 100:.3f}%</div></div>
    <div class="card"><div class="label">Speech / Silence</div><div class="val">{res.speech_ratio * 100:.1f}% / {(1 - res.speech_ratio) * 100:.1f}%</div></div>
    <div class="card"><div class="label">Dead Air (&ge;2.0s)</div><div class="val">{res.dead_air_count} ({res.dead_air_ms:.0f} ms)</div></div>
  </div>
  <div class="box">
    <h3>Transcript &amp; Deterministic Text Metrics</h3>
    <p><strong>ASR Status:</strong> {html.escape(asr_status)}</p>
    <p><strong>Transcript Hypothesis (Unverified):</strong><br/>{html.escape(hypothesis or "Not provided")}</p>
    <p><strong>Human Reference Transcript:</strong><br/>{html.escape(reference or "Not provided")}</p>
    <p><strong>WER:</strong> {html.escape(wer_str)} &nbsp;|&nbsp; <strong>CER:</strong> {html.escape(cer_str)}</p>
  </div>
  <div class="box">
    <h3>Diagnostic Notes</h3>
    <ul>{notes_li}</ul>
  </div>
</body>
</html>"""
