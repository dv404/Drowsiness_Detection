"""Driver fatigue explanation generator (optional Groq LLM + deterministic fallback)."""

from __future__ import annotations

import os
from typing import Dict

import numpy as np

from .config import EAR_THRESH, MAR_THRESH
from .model import LEVEL_LABELS


def summarize_sequence(
    raw_sequence: np.ndarray,
    ear_thresh: float = EAR_THRESH,
    mar_thresh: float = MAR_THRESH,
) -> Dict[str, float]:
    """Compute interpretable physiological summary statistics from raw `[ear, mar]` frames."""
    seq = np.asarray(raw_sequence, dtype=np.float32)
    ears = seq[:, 0]
    valid_ears = ears[(ears > 0.0) & (ears < 1.0)]
    mars = seq[:, 1]
    valid_mars = mars[mars >= 0.0]

    if valid_ears.size == 0:
        return {
            "valid_frames": 0.0,
            "avg_ear": 0.0,
            "min_ear": 0.0,
            "closed_frames": 0.0,
            "avg_mar": 0.0,
            "max_mar": 0.0,
            "yawn_frames": 0.0,
        }

    return {
        "valid_frames": float(valid_ears.size),
        "avg_ear": float(np.mean(valid_ears)),
        "min_ear": float(np.min(valid_ears)),
        "closed_frames": float(np.sum(valid_ears < ear_thresh)),
        "avg_mar": float(np.mean(valid_mars)) if valid_mars.size else 0.0,
        "max_mar": float(np.max(valid_mars)) if valid_mars.size else 0.0,
        "yawn_frames": float(np.sum(valid_mars > mar_thresh)) if valid_mars.size else 0.0,
    }


def explain_deterministic(
    raw_sequence: np.ndarray,
    prob: float,
    level: int,
    rule_triggered: int,
    ear_thresh: float = EAR_THRESH,
    mar_thresh: float = MAR_THRESH,
) -> str:
    """Generate a logically consistent, offline explanation from raw physiological metrics."""
    stats = summarize_sequence(raw_sequence, ear_thresh=ear_thresh, mar_thresh=mar_thresh)
    if stats["valid_frames"] == 0:
        return "Insufficient valid facial landmark data to evaluate driver alertness."

    status, _, action = LEVEL_LABELS.get(level, LEVEL_LABELS[0])
    closed = int(stats["closed_frames"])
    yawns = int(stats["yawn_frames"])
    return (
        f"Status: {status} (model probability {prob:.2f}, physiological rule={'triggered' if rule_triggered else 'clear'}). "
        f"Avg EAR {stats['avg_ear']:.3f} (min {stats['min_ear']:.3f}, {closed} frames < {ear_thresh:.2f}), "
        f"Avg MAR {stats['avg_mar']:.3f} (max {stats['max_mar']:.3f}, {yawns} frames > {mar_thresh:.2f}). "
        f"{action}"
    )


def explain_with_llm(
    raw_sequence: np.ndarray,
    prob: float,
    level: int,
    rule_triggered: int,
    model_name: str = "llama-3.1-8b-instant",
    ear_thresh: float = EAR_THRESH,
    mar_thresh: float = MAR_THRESH,
) -> str:
    """Generate a concise driver fatigue explanation via Groq API if GROQ_API_KEY is set.

    Falls back to `explain_deterministic` when `GROQ_API_KEY` is missing or the API
    request fails, and never embeds or logs credentials.
    """
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return explain_deterministic(
            raw_sequence, prob, level, rule_triggered, ear_thresh=ear_thresh, mar_thresh=mar_thresh
        )

    stats = summarize_sequence(raw_sequence, ear_thresh=ear_thresh, mar_thresh=mar_thresh)
    if stats["valid_frames"] == 0:
        return "Insufficient valid facial landmark data to evaluate driver alertness."

    status, _, _ = LEVEL_LABELS.get(level, LEVEL_LABELS[0])
    eyes_closed_avg = stats["avg_ear"] < ear_thresh
    yawning_detected = stats["yawn_frames"] > 0

    prompt = (
        "You are a driver fatigue analysis assistant.\n\n"
        "Verified physiological measurements (raw, unnormalized):\n"
        f"- System status: {status} (level={level})\n"
        f"- Model drowsiness probability: {prob:.2f}\n"
        f"- Rule triggered: {bool(rule_triggered)}\n"
        f"- Average EAR: {stats['avg_ear']:.3f} (threshold {ear_thresh:.2f}; avg below threshold={eyes_closed_avg})\n"
        f"- Minimum EAR: {stats['min_ear']:.3f} ({int(stats['closed_frames'])} closed-eye frames)\n"
        f"- Average MAR: {stats['avg_mar']:.3f}, Max MAR: {stats['max_mar']:.3f} "
        f"(threshold {mar_thresh:.2f}; yawn frames={int(stats['yawn_frames'])}, yawning={yawning_detected})\n\n"
        "Summarize the driver's condition and recommended action in 2 concise sentences. "
        "Do not contradict the measured boolean flags above."
    )

    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=150,
        )
        content = response.choices[0].message.content
        if content:
            return content.strip()
    except Exception:
        pass

    return explain_deterministic(
        raw_sequence, prob, level, rule_triggered, ear_thresh=ear_thresh, mar_thresh=mar_thresh
    )
