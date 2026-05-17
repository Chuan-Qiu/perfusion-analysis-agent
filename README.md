# Perfusion Data Analysis Agent

Analyses pancreatic islet perifusion data for HPAP donors and classifies each donor as **normal**, **borderline**, or **diabetic** using an AI-driven tool-use loop.

**Architecture:** Anthropic Native SDK + LangGraph

---

## Setup

### 1. Folder structure

Keep the folder exactly as provided — do not move files around:

```
task 2/
  perfusion_agent.py
  perfusion_data/
    HPAP-020/Perifusions/HPAP-020_Perifusion_data.csv
    HPAP-134/Perifusions/HPAP-134_Perifusion_data.csv
    HPAP-140/Perifusions/HPAP-140_Perifusion_data.csv
```

### 2. Install dependencies

```bash
pip install anthropic langgraph numpy pandas matplotlib
```

### 3. Set your Anthropic API key

The script reads `ANTHROPIC_API_KEY` from the environment. Set it before running:

```bash
# macOS / Linux
export ANTHROPIC_API_KEY="sk-ant-api03-..."

# Windows (Command Prompt)
set ANTHROPIC_API_KEY=sk-ant-api03-...
```

You need an [Anthropic account](https://console.anthropic.com/) to obtain a key.

---

## Run

```bash
cd "task 2"
python3 perfusion_agent.py
```

---

## Output

All outputs are written to `task 2/output/`:

| File | Description |
|------|-------------|
| `plots/01_HPAP-020_perifusion.png` | Dual-axis perifusion plot (insulin + glucagon) |
| `plots/02_HPAP-134_perifusion.png` | Dual-axis perifusion plot |
| `plots/03_HPAP-140_perifusion.png` | Dual-axis perifusion plot |
| `plots/04_stimulation_indices.png` | SI comparison across donors |
| `plots/05_metrics_heatmap.png` | Metrics heatmap |
| `plots/06_phase_means.png` | Mean insulin per stimulus phase |
| `analysis_report.txt` | Full metrics + AI interpretation + classifications |
| `execution_trace.txt` | Step-by-step LangGraph + API call log |

---

## Running on the bundled mock dataset

This repo ships with a synthetic HPAP-style dataset under `mock_data/`
(`MOCK-001`, `MOCK-002`, `MOCK-003`). The agent can be pointed at it via two
environment variables:

```bash
PERFUSION_DATA_DIR=mock_data \
PERFUSION_OUTPUT_DIR=output_mock \
python3 perfusion_agent.py
```

The original HPAP perifusion data and its analysis output are not included in
this repository. Place HPAP CSVs under `perfusion_data/<DONOR_ID>/Perifusions/`
to run the default flow described above.

`mock_data/_generate_hpap_format.py` is the script that builds the
`MOCK-00N/Perifusions/` CSVs from the simpler `sample_data_donor*.csv`
templates also kept in `mock_data/`.

The agent also auto-loads a `.env` file in `task 2/` if present (used to inject
`ANTHROPIC_API_KEY`). A template is **not** committed — create your own.
