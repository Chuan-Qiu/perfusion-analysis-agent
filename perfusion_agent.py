"""
Perfusion Data Analysis Agent
==============================
Architecture:
  - Anthropic Native SDK  →  AI-driven tool-use loop for analysis & classification
  - LangGraph             →  Workflow state machine orchestrating the pipeline

Goal: Determine whether pancreatic islets from HPAP donors are in a
      normal or diabetic condition based on perifusion secretion data.
"""

import json
import os
import textwrap
from pathlib import Path
from typing import TypedDict, List, Dict, Any

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import anthropic
from langgraph.graph import StateGraph, END

# ──────────────────────────────────────────────────────────────────────────────
# Optional .env loader (no external dependency)
# ──────────────────────────────────────────────────────────────────────────────

_ENV_PATH = Path(__file__).parent / ".env"
if _ENV_PATH.exists():
    for _line in _ENV_PATH.read_text().splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _k, _v = _line.split("=", 1)
        _k, _v = _k.strip(), _v.strip().strip('"').strip("'")
        if _k and _k not in os.environ:
            os.environ[_k] = _v

# ──────────────────────────────────────────────────────────────────────────────
# Paths & constants  (data/output dirs overridable via env vars)
# ──────────────────────────────────────────────────────────────────────────────

_BASE = Path(__file__).parent
DATA_DIR = Path(os.environ.get("PERFUSION_DATA_DIR", _BASE / "perfusion_data"))
if not DATA_DIR.is_absolute():
    DATA_DIR = _BASE / DATA_DIR
OUTPUT_DIR = Path(os.environ.get("PERFUSION_OUTPUT_DIR", _BASE / "output"))
if not OUTPUT_DIR.is_absolute():
    OUTPUT_DIR = _BASE / OUTPUT_DIR
PLOTS_DIR = OUTPUT_DIR / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

DONORS = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])

_PALETTE = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C", "#E67E22", "#34495E"]
DONOR_COLORS = {donor: _PALETTE[i % len(_PALETTE)] for i, donor in enumerate(DONORS)}

# Stimulus phases and their time windows (inclusive)
STIMULUS_PHASES = {
    "Basal (No Stimuli)": (20, 29),
    "Amino Acids 4mM": (30, 60),
    "AA + Glucose 3mM": (61, 80),
    "AA + Glucose 16.7mM": (81, 100),
    "AA + Glucose 16.7mM + IBMX": (101, 120),
    "Washout (No Stimuli)": (121, 140),
    "KCl 30mM": (141, 159),
}

# Phase shading colors for plots
PHASE_BANDS = [
    ("#EEEEEE", (20, 29)),  # basal
    ("#FFF9C4", (30, 60)),  # AA
    ("#B3E5FC", (61, 80)),  # low glucose
    ("#C8E6C9", (81, 100)),  # high glucose
    ("#BBDEFB", (101, 120)),  # IBMX
    ("#EEEEEE", (121, 140)),  # washout
    ("#FFCDD2", (141, 159)),  # KCl
]

ANTHROPIC_MODEL = "claude-opus-4-5"


# ──────────────────────────────────────────────────────────────────────────────
# LangGraph state
# ──────────────────────────────────────────────────────────────────────────────


class AnalysisState(TypedDict):
    data: Dict[str, Any]  # donor_id → pd.DataFrame
    metrics: Dict[str, Any]  # donor_id → metric dict
    plots_saved: List[str]  # file paths of generated plots
    ai_analysis: str  # final LLM narrative
    classification: Dict[str, Any]  # donor_id → {classification, confidence, reasoning}
    trace: List[str]  # human-readable execution log


# ──────────────────────────────────────────────────────────────────────────────
# CSV loading helper
# ──────────────────────────────────────────────────────────────────────────────


def load_donor_csv(donor_id: str) -> pd.DataFrame:
    """
    Load perifusion CSV.

    HPAP-020 uses a single header row with units embedded in column names.
    HPAP-134 / HPAP-140 use two header rows (row 0 = names, row 1 = units).
    We auto-detect by checking whether the second raw row starts with a number.
    """
    path = DATA_DIR / donor_id / "Perifusions" / f"{donor_id}_Perifusion_data.csv"
    preview = pd.read_csv(path, nrows=3, header=None)

    try:
        float(str(preview.iloc[1, 0]).strip())
        # Row 1 is already a data row → single-header format (HPAP-020)
        df = pd.read_csv(path)
    except (ValueError, TypeError):
        # Row 1 is a units row → skip it
        df = pd.read_csv(path, skiprows=[1])

    # Normalise column names
    rename = {}
    for col in df.columns:
        c = col.strip().lower().rstrip(",")
        if "time" in c:
            rename[col] = "time"
        elif "stimulus" in c:
            rename[col] = "stimulus"
        elif "insulin" in c and "release" in c:
            rename[col] = "insulin_release"
        elif "glucagon" in c and "release" in c:
            rename[col] = "glucagon_release"
        elif "dna" in c:
            rename[col] = "dna_content"
        elif "insulin" in c and "content" in c:
            rename[col] = "insulin_content"
        elif "glucagon" in c and "content" in c:
            rename[col] = "glucagon_content"

    df = df.rename(columns=rename)
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["insulin_release"] = pd.to_numeric(df["insulin_release"], errors="coerce")
    df["glucagon_release"] = pd.to_numeric(df["glucagon_release"], errors="coerce")
    df = df.dropna(subset=["time"])
    df["donor"] = donor_id
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Metric computation
# ──────────────────────────────────────────────────────────────────────────────


def compute_donor_metrics(df: pd.DataFrame) -> Dict[str, float]:
    def insulin_mean(t1, t2):
        s = df[(df["time"] >= t1) & (df["time"] <= t2)]["insulin_release"]
        return float(s.mean()) if len(s) else 0.0

    def insulin_peak(t1, t2):
        s = df[(df["time"] >= t1) & (df["time"] <= t2)]["insulin_release"]
        return float(s.max()) if len(s) else 0.0

    def glucagon_mean(t1, t2):
        s = df[(df["time"] >= t1) & (df["time"] <= t2)]["glucagon_release"]
        return float(s.mean()) if len(s) else 0.0

    basal = insulin_mean(20, 29)
    high_glucose_insulin_peak = insulin_peak(81, 100)
    high_glucose_insulin_mean = insulin_mean(81, 100)
    first_phase_insulin_peak = insulin_peak(81, 90)  # first 10 min of high-glucose
    ibmx_insulin_peak = insulin_peak(101, 120)
    ibmx_insulin_mean = insulin_mean(101, 120)
    kcl_insulin_peak = insulin_peak(141, 159)
    kcl_insulin_mean = insulin_mean(141, 159)
    aa_insulin_mean = insulin_mean(30, 60)
    low_glucose_insulin_mean = insulin_mean(61, 80)

    si_high_glucose = round(high_glucose_insulin_peak / basal, 2) if basal > 0 else 0.0
    si_ibmx = round(ibmx_insulin_peak / basal, 2) if basal > 0 else 0.0
    si_kcl = round(kcl_insulin_peak / basal, 2) if basal > 0 else 0.0

    glucagon_basal = glucagon_mean(20, 29)
    glucagon_at_high_glucose = glucagon_mean(81, 100)
    glucagon_suppression_pct = (
        round((glucagon_basal - glucagon_at_high_glucose) / glucagon_basal * 100, 1)
        if glucagon_basal > 0
        else 0.0
    )

    return {
        "basal_insulin_mean": round(basal, 4),
        "aa_insulin_mean": round(aa_insulin_mean, 4),
        "low_glucose_insulin_mean": round(low_glucose_insulin_mean, 4),
        "high_glucose_insulin_peak": round(high_glucose_insulin_peak, 4),
        "high_glucose_insulin_mean": round(high_glucose_insulin_mean, 4),
        "first_phase_insulin_peak": round(first_phase_insulin_peak, 4),
        "ibmx_insulin_peak": round(ibmx_insulin_peak, 4),
        "ibmx_insulin_mean": round(ibmx_insulin_mean, 4),
        "kcl_insulin_peak": round(kcl_insulin_peak, 4),
        "kcl_insulin_mean": round(kcl_insulin_mean, 4),
        "SI_high_glucose": si_high_glucose,
        "SI_IBMX": si_ibmx,
        "SI_KCl": si_kcl,
        "glucagon_basal_mean": round(glucagon_basal, 2),
        "glucagon_at_high_glucose": round(glucagon_at_high_glucose, 2),
        "glucagon_suppression_pct": glucagon_suppression_pct,
    }


# ──────────────────────────────────────────────────────────────────────────────
# NODE 1 — Load data
# ──────────────────────────────────────────────────────────────────────────────


def node_load_data(state: AnalysisState) -> AnalysisState:
    trace = state.get("trace", [])
    trace.append("=" * 60)
    trace.append("NODE 1: load_data")
    trace.append("=" * 60)

    data: Dict[str, Any] = {}
    for donor in DONORS:
        df = load_donor_csv(donor)
        data[donor] = df
        trace.append(
            f"  {donor}: {len(df)} rows  |  "
            f"time {int(df['time'].min())}–{int(df['time'].max())} min  |  "
            f"insulin range [{df['insulin_release'].min():.3f}, "
            f"{df['insulin_release'].max():.3f}] ng/100 islets/min"
        )

    state["data"] = data
    state["trace"] = trace
    return state


# ──────────────────────────────────────────────────────────────────────────────
# NODE 2 — Compute metrics
# ──────────────────────────────────────────────────────────────────────────────


def node_compute_metrics(state: AnalysisState) -> AnalysisState:
    trace = state["trace"]
    trace.append("")
    trace.append("=" * 60)
    trace.append("NODE 2: compute_metrics")
    trace.append("=" * 60)

    metrics: Dict[str, Any] = {}
    for donor, df in state["data"].items():
        m = compute_donor_metrics(df)
        metrics[donor] = m
        trace.append(
            f"  {donor}: basal={m['basal_insulin_mean']:.4f}  "
            f"peak_G16.7={m['high_glucose_insulin_peak']:.4f}  "
            f"SI_G={m['SI_high_glucose']}×  SI_IBMX={m['SI_IBMX']}×  "
            f"SI_KCl={m['SI_KCl']}×"
        )

    state["metrics"] = metrics
    state["trace"] = trace
    return state


# ──────────────────────────────────────────────────────────────────────────────
# NODE 3 — Generate plots
# ──────────────────────────────────────────────────────────────────────────────

# Stimulus bars matching the reference figure layout
# Each entry: (label, x_start, x_end, y_level)  — y_level is stacking tier (0=bottom)
STIM_BARS = [
    ("AAM, 4.0 mM", 30, 120, 0),
    ("G, 3", 61, 80, 1),
    ("G, 16.7", 81, 120, 2),
    ("IBMX, 0.1 mM", 101, 120, 3),
    ("KCl", 141, 159, 0),
]


def _draw_stimulus_bars(ax, ins_ymax):
    """
    Draw nested stimulus bars in data coordinates just above the peak data value.
    Y-axis is extended exactly enough to fit all tiers with no wasted space.
    Returns the new y_top needed for ax.set_ylim.
    """
    tier_step = ins_ymax * 0.07  # vertical spacing per tier
    base_y = ins_ymax * 1.15  # just above the data peak

    for label, x1, x2, tier in STIM_BARS:
        y = base_y + tier * tier_step
        ax.annotate(
            "",
            xy=(x2, y),
            xytext=(x1, y),
            arrowprops=dict(arrowstyle="-", color="black", lw=1.5),
        )
        ax.text(
            (x1 + x2) / 2,
            y + tier_step * 0.15,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    max_tier = max(t for _, _, _, t in STIM_BARS)
    y_top = base_y + max_tier * tier_step + tier_step * 1.1
    return y_top


def _reference_style_plot(df: pd.DataFrame, ins_ymax: float, gluc_ymax: float):
    """
    Generate one dual-Y-axis perifusion plot per donor, styled after the HPAP reference figures.
    Left axis (black): Insulin Release  |  Right axis (red): Glucagon Release
    """
    fig, ax1 = plt.subplots(figsize=(7, 5.5))
    fig.subplots_adjust(top=0.93, bottom=0.12, left=0.14, right=0.86)

    # --- Insulin (left, black) ---
    ins = df.dropna(subset=["insulin_release"])
    ax1.plot(
        ins["time"],
        ins["insulin_release"],
        color="black",
        lw=1.5,
        marker="o",
        ms=4,
        label="Insulin",
        zorder=3,
    )
    ax1.set_xlim(20, 160)
    ax1.set_xlabel("Duration of Perifusion, min", fontsize=12, fontweight="bold")
    ax1.set_ylabel(
        "Insulin Release\n" + r"($\it{ng/100\ islets/min}$)", fontsize=11, color="black"
    )
    ax1.tick_params(axis="y", labelcolor="black")
    ax1.spines["top"].set_visible(False)

    # --- Glucagon (right, red) ---
    ax2 = ax1.twinx()
    gluc = df.dropna(subset=["glucagon_release"])
    ax2.plot(
        gluc["time"],
        gluc["glucagon_release"],
        color="red",
        lw=1.5,
        marker="o",
        ms=4,
        label="Glucagon",
        zorder=3,
    )
    ax2.set_ylim(0, gluc_ymax)
    ax2.set_ylabel(
        "Glucagon Release\n" + r"($\it{pg/100\ islets/min}$)", fontsize=11, color="red"
    )
    ax2.tick_params(axis="y", labelcolor="red")
    ax2.spines["top"].set_visible(False)

    # --- Stimulus bars just above data, Y-axis extended to fit ---
    y_top = _draw_stimulus_bars(ax1, ins_ymax)
    ax1.set_ylim(0, y_top)

    # --- Legend ---
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper right",
        fontsize=9,
        frameon=True,
        handlelength=1.5,
        handletextpad=0.5,
    )

    return fig


def node_generate_plots(state: AnalysisState) -> AnalysisState:
    trace = state["trace"]
    trace.append("")
    trace.append("=" * 60)
    trace.append("NODE 3: generate_plots")
    trace.append("=" * 60)

    plots_saved: List[str] = []

    # ── Plots 1–3: One reference-style dual-axis plot per donor ──────────────
    for idx, donor in enumerate(DONORS, start=1):
        df = state["data"][donor]
        ins_max = float(df["insulin_release"].max()) * 1.25
        gluc_max = float(df["glucagon_release"].max()) * 1.25

        fig = _reference_style_plot(df, ins_max, gluc_max)
        p_abs = PLOTS_DIR / f"0{idx}_{donor}_perifusion.png"
        p_rel = str(p_abs.relative_to(OUTPUT_DIR.parent))
        fig.savefig(p_abs, dpi=150, bbox_inches="tight")
        plt.close()
        plots_saved.append(p_rel)
        trace.append(f"  Saved: {p_rel}")

    # ── Plot 4: Stimulation index comparison ─────────────────────────────────
    si_keys = ["SI_high_glucose", "SI_IBMX", "SI_KCl"]
    si_labels = ["High Glucose\n(16.7 mM)", "High Glucose\n+ IBMX", "KCl\n(30 mM)"]
    x = np.arange(len(DONORS))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (key, label) in enumerate(zip(si_keys, si_labels)):
        vals = [state["metrics"][d][key] for d in DONORS]
        bars = ax.bar(
            x + i * width,
            vals,
            width,
            label=label,
            edgecolor="black",
            lw=0.6,
            color=[DONOR_COLORS[d] for d in DONORS],
            alpha=0.6 + 0.2 * i,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.15,
                f"{v:.1f}×",
                ha="center",
                fontsize=8,
                fontweight="bold",
            )
    ax.axhline(3, color="gray", ls="--", lw=1.2, label="Normal threshold (SI=3)")
    ax.axhline(2, color="gray", ls=":", lw=1.0, label="Impaired threshold (SI=2)")
    ax.set_xticks(x + width)
    ax.set_xticklabels(DONORS, fontsize=11)
    ax.set_ylabel("Stimulation Index  (Peak / Basal)", fontsize=10)
    ax.set_title(
        "Stimulation Indices by Donor & Stimulus", fontsize=12, fontweight="bold"
    )
    ax.legend(fontsize=8)
    plt.tight_layout()
    p_abs = PLOTS_DIR / "04_stimulation_indices.png"
    p_rel = str(p_abs.relative_to(OUTPUT_DIR.parent))
    fig.savefig(p_abs, dpi=150, bbox_inches="tight")
    plt.close()
    plots_saved.append(p_rel)
    trace.append(f"  Saved: {p_rel}")

    # ── Plot 4: Metrics heatmap ───────────────────────────────────────────────
    heatmap_keys = [
        ("basal_insulin_mean", "Basal Insulin"),
        ("high_glucose_insulin_peak", "Peak G16.7"),
        ("first_phase_insulin_peak", "1st-Phase\nPeak"),
        ("ibmx_insulin_peak", "IBMX Peak"),
        ("kcl_insulin_peak", "KCl Peak"),
        ("SI_high_glucose", "SI: G16.7"),
        ("SI_IBMX", "SI: IBMX"),
        ("SI_KCl", "SI: KCl"),
        ("glucagon_suppression_pct", "Glucagon\nSupp. (%)"),
    ]
    matrix = np.array(
        [[state["metrics"][d][k] for k, _ in heatmap_keys] for d in DONORS]
    )
    col_max = matrix.max(axis=0, keepdims=True)
    norm = matrix / np.where(col_max > 0, col_max, 1)

    fig, ax = plt.subplots(figsize=(13, 3.5))
    im = ax.imshow(norm, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(heatmap_keys)))
    ax.set_xticklabels([lbl for _, lbl in heatmap_keys], fontsize=9)
    ax.set_yticks(range(len(DONORS)))
    ax.set_yticklabels(DONORS, fontsize=11)
    for i in range(len(DONORS)):
        for j in range(len(heatmap_keys)):
            v = matrix[i, j]
            txt = f"{v:.1f}" if v >= 10 else (f"{v:.2f}" if v < 10 else f"{v:.1f}")
            fg = "black" if 0.25 < norm[i, j] < 0.8 else "white"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=fg)
    plt.colorbar(im, ax=ax, fraction=0.02, label="Column-normalised value")
    ax.set_title(
        "Perifusion Metrics Heatmap  (greener = relatively higher)",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    p_abs = PLOTS_DIR / "05_metrics_heatmap.png"
    p_rel = str(p_abs.relative_to(OUTPUT_DIR.parent))
    fig.savefig(p_abs, dpi=150, bbox_inches="tight")
    plt.close()
    plots_saved.append(p_rel)
    trace.append(f"  Saved: {p_rel}")

    # ── Plot 5: Phase-mean bar chart ──────────────────────────────────────────
    phase_names = ["Basal", "AA 4mM", "G 3mM", "G 16.7mM", "+IBMX", "Washout", "KCl"]
    phase_windows = [
        (20, 29),
        (30, 60),
        (61, 80),
        (81, 100),
        (101, 120),
        (121, 140),
        (141, 159),
    ]

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(phase_names))
    w = 0.25
    for i, donor in enumerate(DONORS):
        df = state["data"][donor]
        means = []
        for t1, t2 in phase_windows:
            s = df[(df["time"] >= t1) & (df["time"] <= t2)]["insulin_release"].dropna()
            means.append(float(s.mean()) if len(s) else 0.0)
        ax.bar(
            x + i * w,
            means,
            w,
            label=donor,
            color=DONOR_COLORS[donor],
            edgecolor="black",
            lw=0.5,
        )
    ax.set_xticks(x + w)
    ax.set_xticklabels(phase_names, fontsize=10)
    ax.set_ylabel("Mean Insulin Release\n(ng / 100 islets / min)", fontsize=10)
    ax.set_title(
        "Mean Insulin Release per Stimulus Phase", fontsize=12, fontweight="bold"
    )
    ax.legend(fontsize=10)
    plt.tight_layout()
    p_abs = PLOTS_DIR / "06_phase_means.png"
    p_rel = str(p_abs.relative_to(OUTPUT_DIR.parent))
    fig.savefig(p_abs, dpi=150, bbox_inches="tight")
    plt.close()
    plots_saved.append(p_rel)
    trace.append(f"  Saved: {p_rel}")

    state["plots_saved"] = plots_saved
    state["trace"] = trace
    return state


# ──────────────────────────────────────────────────────────────────────────────
# NODE 4 — AI interpretation via Anthropic SDK (tool-use agentic loop)
# ──────────────────────────────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "get_all_metrics",
        "description": (
            "Return a JSON object containing computed perifusion metrics for all "
            "three donors (HPAP-020, HPAP-134, HPAP-140)."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_phase_timeseries",
        "description": "Return minute-by-minute insulin and glucagon values for a specific stimulus phase and donor.",
        "input_schema": {
            "type": "object",
            "properties": {
                "donor_id": {
                    "type": "string",
                    "description": "One of: HPAP-020, HPAP-134, HPAP-140",
                },
                "phase": {
                    "type": "string",
                    "enum": list(STIMULUS_PHASES.keys()),
                },
            },
            "required": ["donor_id", "phase"],
        },
    },
    {
        "name": "classify_donor",
        "description": (
            "Record the final islet-function classification for a donor after "
            "completing the analysis. Call this once per donor."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "donor_id": {"type": "string"},
                "classification": {
                    "type": "string",
                    "enum": ["normal", "diabetic", "borderline"],
                },
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "reasoning": {"type": "string"},
            },
            "required": ["donor_id", "classification", "confidence", "reasoning"],
        },
    },
]


def _dispatch_tool(name: str, inp: dict, metrics: dict, data: dict) -> str:
    if name == "get_all_metrics":
        return json.dumps(metrics, indent=2)

    if name == "get_phase_timeseries":
        donor = inp["donor_id"]
        phase = inp["phase"]
        if donor not in data:
            return json.dumps({
                "error": f"Unknown donor_id '{donor}'. Available donors: {list(data.keys())}",
            })
        if phase not in STIMULUS_PHASES:
            return json.dumps({
                "error": f"Unknown phase '{phase}'. Available phases: {list(STIMULUS_PHASES.keys())}",
            })
        t1, t2 = STIMULUS_PHASES[phase]
        df = data[donor]
        sub = df[(df["time"] >= t1) & (df["time"] <= t2)][
            ["time", "insulin_release", "glucagon_release"]
        ].dropna(subset=["insulin_release"])
        return sub.to_string(index=False)

    if name == "classify_donor":
        if inp.get("donor_id") not in data:
            return json.dumps({
                "error": f"Unknown donor_id '{inp.get('donor_id')}'. Available donors: {list(data.keys())}",
            })
        return json.dumps({"status": "classification recorded", **inp})

    return json.dumps({"error": f"Unknown tool: {name}"})


SYSTEM_PROMPT = textwrap.dedent(
    """
    You are a senior endocrinologist and islet biologist with expertise in
    pancreatic beta-cell physiology and the HPAP (Human Pancreas Analysis Program).

    ## Perifusion assay overview
    Isolated pancreatic islets are perfused with sequential stimuli:
      1. Basal (no stimuli, t=20–29 min) — establishes baseline secretion.
      2. Amino Acids 4 mM (t=30–60) — minimal fuel stimulus.
      3. AA + Low Glucose 3 mM (t=61–80) — sub-threshold glucose.
      4. AA + High Glucose 16.7 mM (t=81–100) — strong glucose stimulus.
         Normal beta-cells show a distinct FIRST-PHASE PEAK in minutes 81–90,
         followed by sustained second-phase secretion.
      5. AA + High Glucose 16.7 mM + IBMX 0.1 mM (t=101–120) — cAMP potentiation,
         amplifies glucose-stimulated insulin secretion (GSIS).
      6. Washout / No Stimuli (t=121–140) — recovery.
      7. KCl 30 mM (t=141–159) — depolarises all cells regardless of metabolism;
         tests total secretory capacity.

    ## Classification rules (apply strictly in this order)
    1. Compute SI_high_glucose = peak insulin during G16.7 phase / mean basal insulin.
    2. Apply threshold:
         SI < 2          → diabetic
         2 ≤ SI < 3      → borderline
         SI ≥ 3          → normal
    3. Glucagon dysregulation, first-phase kinetics, and KCl response add nuance to
       the reasoning text but do NOT override the SI-based label.
    4. Confidence:
         high   — SI clearly within one category (< 1.5 or > 3.5)
         medium — SI near a boundary (1.5–2.5 or 2.5–3.5)
         low    — conflicting signals

    ## Instructions
    Use `get_all_metrics` to retrieve quantitative metrics, then `get_phase_timeseries`
    to inspect the dynamics of the high-glucose and IBMX phases for each donor.
    After thorough analysis, call `classify_donor` for each of the three donors.
    Finally, write a comprehensive paragraph summarising your findings and the
    physiological basis for each classification.
"""
).strip()


def node_ai_interpret(state: AnalysisState) -> AnalysisState:
    trace = state["trace"]
    trace.append("")
    trace.append("=" * 60)
    trace.append("NODE 4: ai_interpret  [Anthropic SDK tool-use loop]")
    trace.append("=" * 60)

    client = anthropic.Anthropic()
    classifications: Dict[str, Any] = {}
    donor_list_str = ", ".join(DONORS)
    messages = [
        {
            "role": "user",
            "content": (
                f"Analyse the perifusion data for the following donors: {donor_list_str}. "
                "Use the available tools to query metrics and time-series data, "
                "classify each donor, and then provide your final interpretation. "
                "Use the donor IDs exactly as listed above when calling tools."
            ),
        }
    ]

    trace.append(f"  Model: {ANTHROPIC_MODEL}")
    trace.append(f"  Initial user message: {messages[0]['content'][:80]}...")

    for iteration in range(1, 25):
        trace.append(f"\n  ── Iteration {iteration} ──")
        response = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=4096,
            temperature=0,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )
        trace.append(f"  stop_reason : {response.stop_reason}")
        trace.append(f"  content blocks: {[b.type for b in response.content]}")

        # Collect text and tool calls
        tool_calls = []
        text_parts = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
                trace.append(
                    f"  [text] {block.text[:200]}{'...' if len(block.text) > 200 else ''}"
                )
            elif block.type == "tool_use":
                tool_calls.append(block)
                trace.append(
                    f"  [tool_use] {block.name}  "
                    f"input={json.dumps(block.input)[:120]}"
                )

        # Append assistant turn
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            trace.append("  Agent finished (end_turn).")
            if text_parts:
                state["ai_analysis"] = "\n\n".join(text_parts)
            break

        if response.stop_reason == "tool_use" and tool_calls:
            tool_results = []
            for tc in tool_calls:
                result = _dispatch_tool(
                    tc.name, tc.input, state["metrics"], state["data"]
                )
                trace.append(
                    f"  [tool_result] {tc.name} → "
                    f"{result[:200]}{'...' if len(result) > 200 else ''}"
                )

                if tc.name == "classify_donor":
                    did = tc.input["donor_id"]
                    classifications[did] = {
                        "classification": tc.input["classification"],
                        "confidence": tc.input["confidence"],
                        "reasoning": tc.input["reasoning"],
                    }

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tc.id,
                        "content": result,
                    }
                )

            messages.append({"role": "user", "content": tool_results})
        else:
            # Unexpected stop; collect any remaining text
            if text_parts:
                state["ai_analysis"] = "\n\n".join(text_parts)
            trace.append(
                f"  Unexpected stop_reason: {response.stop_reason}. Exiting loop."
            )
            break

    state["classification"] = classifications
    state["trace"] = trace
    return state


# ──────────────────────────────────────────────────────────────────────────────
# NODE 5 — Save report and trace
# ──────────────────────────────────────────────────────────────────────────────


def node_save_report(state: AnalysisState) -> AnalysisState:
    trace = state["trace"]
    trace.append("")
    trace.append("=" * 60)
    trace.append("NODE 5: save_report")
    trace.append("=" * 60)

    metric_display = [
        ("basal_insulin_mean", "Basal insulin (ng/100 isl/min)"),
        ("high_glucose_insulin_peak", "Peak at G16.7 mM"),
        ("first_phase_insulin_peak", "First-phase peak (t 81–90)"),
        ("ibmx_insulin_peak", "Peak at +IBMX"),
        ("kcl_insulin_peak", "Peak at KCl"),
        ("SI_high_glucose", "Stimulation Index G16.7"),
        ("SI_IBMX", "Stimulation Index IBMX"),
        ("SI_KCl", "Stimulation Index KCl"),
        ("glucagon_suppression_pct", "Glucagon suppression (%)"),
    ]

    lines = [
        "# Perfusion Data Analysis Report",
        "",
        f"**Architecture:** Anthropic Native SDK + LangGraph  ",
        f"**Model:** {ANTHROPIC_MODEL}  ",
        f"**Donors:** {', '.join(DONORS)}",
        "",
        "---",
        "",
        "## Computed Metrics",
        "",
    ]

    # Metrics table
    header = "| Metric | " + " | ".join(DONORS) + " |"
    sep    = "| --- | " + " | ".join(["---"] * len(DONORS)) + " |"
    lines += [header, sep]
    for key, label in metric_display:
        row = f"| {label} | " + " | ".join(str(state["metrics"][d][key]) for d in DONORS) + " |"
        lines.append(row)

    lines += [
        "",
        "---",
        "",
        "## AI Interpretation",
        "",
        state.get("ai_analysis", "*(no narrative produced)*"),
        "",
        "---",
        "",
        "## Classifications",
        "",
    ]

    for donor in DONORS:
        cls = state["classification"].get(donor, {})
        label = cls.get("classification", "UNKNOWN").upper()
        conf = cls.get("confidence", "?")
        reason = cls.get("reasoning", "—")
        lines += [
            f"### {donor}: {label} *(confidence: {conf})*",
            "",
            reason,
            "",
        ]

    lines += [
        "---",
        "",
        "## Plots Generated",
        "",
    ]
    for p in state["plots_saved"]:
        lines.append(f"- `{p}`")

    report_text = "\n".join(lines)

    report_path = OUTPUT_DIR / "analysis_report.md"
    report_path.write_text(report_text, encoding="utf-8")
    trace.append(f"  Report → {report_path.relative_to(OUTPUT_DIR.parent)}")

    print("\n" + report_text)

    trace_path = OUTPUT_DIR / "execution_trace.txt"
    trace.append(f"  Trace  → {trace_path.relative_to(OUTPUT_DIR.parent)}")
    trace_path.write_text("\n".join(trace), encoding="utf-8")

    state["trace"] = trace
    return state


# ──────────────────────────────────────────────────────────────────────────────
# LangGraph workflow assembly
# ──────────────────────────────────────────────────────────────────────────────


def build_graph():
    wf = StateGraph(AnalysisState)

    wf.add_node("load_data", node_load_data)
    wf.add_node("compute_metrics", node_compute_metrics)
    wf.add_node("generate_plots", node_generate_plots)
    wf.add_node("ai_interpret", node_ai_interpret)
    wf.add_node("save_report", node_save_report)

    wf.set_entry_point("load_data")
    wf.add_edge("load_data", "compute_metrics")
    wf.add_edge("compute_metrics", "generate_plots")
    wf.add_edge("generate_plots", "ai_interpret")
    wf.add_edge("ai_interpret", "save_report")
    wf.add_edge("save_report", END)

    return wf.compile()


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Perfusion Data Analysis Agent")
    print("Architecture: Anthropic Native SDK + LangGraph")
    print("=" * 60)

    graph = build_graph()

    initial_state: AnalysisState = {
        "data": {},
        "metrics": {},
        "plots_saved": [],
        "ai_analysis": "",
        "classification": {},
        "trace": ["PERFUSION AGENT — EXECUTION TRACE", "=" * 60, ""],
    }

    final_state = graph.invoke(initial_state)

    print("\n✓ Agent completed successfully.")
    print(f"  Plots  : {PLOTS_DIR}")
    print(f"  Report : {OUTPUT_DIR / 'analysis_report.md'}")
    print(f"  Trace  : {OUTPUT_DIR / 'execution_trace.txt'}")
