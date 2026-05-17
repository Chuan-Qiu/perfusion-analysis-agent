"""
Convert the simple mock_data sample_data_donorN.csv files into HPAP-format
perifusion CSVs (time 20-159 min, 7 stimulus phases) so they can be consumed
by the existing perfusion_agent.py pipeline.

This preserves each donor's relative secretion profile from the simple mock data
(basal vs high-glucose vs KCl) and extends it across the full HPAP protocol.
"""

import csv
import random
from pathlib import Path

random.seed(42)

HERE = Path(__file__).parent

# (donor_id, anchors derived from sample_data_donorN.csv:
#   basal_ins, peak_ins, basal_gluc, peak_gluc_supp, kcl_ins, dna, ins_content, gluc_content
DONORS = [
    # Donor 1 — normal-like (mirrors sample_data_donor1.csv)
    ("MOCK-001",
     dict(basal_ins=0.12, peak_ins=1.78, basal_gluc=46.0, gluc_at_g=13.5,
          kcl_ins=1.10, kcl_gluc=21.0, ibmx_amp=1.8,
          dna=12.1, ins_content=180.5, gluc_content=320.4)),
    # Donor 2 — diabetic-like (mirrors sample_data_donor2.csv: flat response)
    ("MOCK-002",
     dict(basal_ins=0.085, peak_ins=0.25, basal_gluc=62.5, gluc_at_g=56.0,
          kcl_ins=0.28, kcl_gluc=55.0, ibmx_amp=1.3,
          dna=10.3, ins_content=85.2, gluc_content=410.3)),
    # Donor 3 — borderline (mirrors sample_data_donor3.csv: blunted but present)
    ("MOCK-003",
     dict(basal_ins=0.105, peak_ins=0.85, basal_gluc=52.5, gluc_at_g=27.5,
          kcl_ins=0.65, kcl_gluc=36.0, ibmx_amp=1.5,
          dna=11.2, ins_content=130.1, gluc_content=365.2)),
]

STIMULUS_LABEL = {
    "basal":   "No Stimuli",
    "aa":      "Amino acid Mixure, 4 mM",
    "ag3":     "AA + Glucose, 3 mM",
    "ag167":   "AA + Glucose, 16.7 mM",
    "ibmx":    "AA + Glucose, 16.7 mM + IBMX, 0.1 mM",
    "washout": "No Stimuli",
    "kcl":     "KCl, 30 mM",
}

# (phase_key, t_start, t_end_inclusive)
PHASE_WINDOWS = [
    ("basal",   20,  29),
    ("aa",      30,  60),
    ("ag3",     61,  80),
    ("ag167",   81, 100),
    ("ibmx",   101, 120),
    ("washout",121, 140),
    ("kcl",    141, 159),
]


def jitter(value, frac=0.06):
    """Add +/- frac fractional noise."""
    return value * (1 + random.uniform(-frac, frac))


def insulin_for(phase, t, p):
    """Generate insulin release value for given phase & timepoint."""
    basal = p["basal_ins"]
    peak  = p["peak_ins"]
    if phase == "basal":
        return jitter(basal)
    if phase == "aa":
        # Slight rise above basal during amino acids
        return jitter(basal * 1.4)
    if phase == "ag3":
        # Mild rise — sub-threshold glucose
        return jitter(basal * 2.2)
    if phase == "ag167":
        # First-phase peak at t=85, sustained second phase
        if t <= 84:
            ramp = (t - 80) / 5.0  # 0 → 1 across t=81..85
            return jitter(basal + (peak - basal) * ramp)
        if t <= 90:
            return jitter(peak * (1.0 - 0.05 * (t - 85)))  # decay slightly
        return jitter(peak * 0.75)  # sustained second phase
    if phase == "ibmx":
        amp = peak * p["ibmx_amp"]
        if t <= 105:
            ramp = (t - 100) / 5.0
            return jitter(peak * 0.75 + (amp - peak * 0.75) * ramp)
        return jitter(amp * (0.95 - 0.01 * (t - 105)))
    if phase == "washout":
        # Decay back toward basal
        decay = max(0.0, 1.0 - (t - 121) / 15.0)
        return jitter(basal + (peak * 0.3) * decay)
    if phase == "kcl":
        kcl = p["kcl_ins"]
        if t <= 145:
            ramp = (t - 140) / 5.0
            return jitter(p["basal_ins"] + (kcl - p["basal_ins"]) * ramp)
        return jitter(kcl * (1.0 - 0.02 * (t - 145)))
    return jitter(basal)


def glucagon_for(phase, t, p):
    """Generate glucagon release value for given phase & timepoint."""
    basal_g = p["basal_gluc"]
    gluc_at_g = p["gluc_at_g"]
    if phase == "basal":
        return jitter(basal_g)
    if phase == "aa":
        # AA stimulates glucagon
        return jitter(basal_g * 0.85)
    if phase == "ag3":
        # Mild suppression
        return jitter(basal_g * 0.65)
    if phase == "ag167":
        # Strong suppression in healthy donors
        if t <= 85:
            ramp = (t - 80) / 5.0
            return jitter(basal_g - (basal_g - gluc_at_g) * ramp)
        return jitter(gluc_at_g)
    if phase == "ibmx":
        return jitter(gluc_at_g * 0.85)
    if phase == "washout":
        decay = max(0.0, 1.0 - (t - 121) / 15.0)
        return jitter(gluc_at_g + (basal_g - gluc_at_g) * (1 - decay))
    if phase == "kcl":
        return jitter(p["kcl_gluc"])
    return jitter(basal_g)


def write_donor_csv(donor_id, p):
    out_dir = HERE / donor_id / "Perifusions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{donor_id}_Perifusion_data.csv"

    header = [
        "Time (min)",
        "Stimulus",
        "Insulin Release (ng/100 islets/min)",
        "Glucagon Release (pg/100 islets/min)",
        "DNA content (ng/islet)",
        "Insulin Content  (ng/islet)",
        "Glucagon Content (pg/islet)",
    ]

    rows = []
    first_data_row = True
    for phase, t_start, t_end in PHASE_WINDOWS:
        label = STIMULUS_LABEL[phase]
        for t in range(t_start, t_end + 1):
            ins = round(insulin_for(phase, t, p), 6)
            gluc = round(glucagon_for(phase, t, p), 2)
            if first_data_row:
                row = [f"{float(t):.1f}", label, ins, gluc,
                       p["dna"], p["ins_content"], p["gluc_content"]]
                first_data_row = False
            else:
                row = [f"{float(t):.1f}", label, ins, gluc, "", "", ""]
            rows.append(row)

    # Final blank row at t=160 mirrors HPAP-020 trailing row
    rows.append(["160.0", "KCl, 30 mM", "", "", "", "", ""])

    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    print(f"  Wrote {out_path.relative_to(HERE.parent)}  ({len(rows)} rows)")


if __name__ == "__main__":
    print("Generating HPAP-format mock CSVs:")
    for donor_id, profile in DONORS:
        write_donor_csv(donor_id, profile)
    print("Done.")
