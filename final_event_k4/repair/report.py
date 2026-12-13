"""Render the side-by-side research record from verified trial summaries."""

import json
from pathlib import Path

OUT = Path("final_event_k4/repair")
MODELS = {"qwen": "Qwen2-Audio", "dasheng": "MiDashengLM"}
DOMAINS = {
    "ESC": "ESC",
    "DESED": "DESED",
    "Urban0": "Urban 0 dB",
    "Urban6": "Urban 6 dB",
    "DogEngine": "Dog/engine",
}


def interval(e):
    v, l, h = (e[k] for k in ("estimate", "low", "high")) if isinstance(e, dict) else e
    return f"{100 * v:+.1f} [{100 * l:+.1f}, {100 * h:+.1f}]"


def main():
    s = json.loads((OUT / "summary.json").read_text())
    fresh = json.loads((OUT / "fresh_summary.json").read_text())
    manifest = json.loads((OUT / "fresh.json").read_text())
    lines = [
        "# Can the readout diagnostic predict which side to repair?",
        "",
        "The two interventions start from the original frozen K=4 question writer. Three rank-one updates to attention query projections are active only on the writer suffix or only on the native reader. We use identical initial matrices, balanced supervision and optimization schedules within each backbone. Each fitted arm sees 192 training clips twice. Under this design the intervention tests which of these two localized adapters works. Other layers, training losses and adapter sizes remain open.",
        "",
        "The joint ESC endpoint requires a positive lower 95% source-group bound on the redirected paired gain and a matched paired lower bound of at least −5 percentage points relative to the original interface. Bootstrap draws keep the three seeds fixed. The prediction specified in advance favored a reader repair for Qwen and a writer repair for MiDashengLM. [Protocol](protocol.txt)",
        "",
        "| Domain | Backbone | Original M / R | Writer M / R | Reader M / R |",
        "|---|---|---:|---:|---:|",
    ]
    for d, title in DOMAINS.items():
        for name, label in MODELS.items():
            b = s[d][name]
            cells = [
                " / ".join(
                    f"{100 * b[arm][k]['estimate']:.1f}"
                    for k in ("matched_pair", "redirect_pair")
                )
                for arm in ("original", "writer", "reader")
            ]
            lines.append("| " + " | ".join([title, label, *cells]) + " |")
    lines += [
        "",
        "M and R denote complementary-pair both-correct percentages on the original and independent follow-up questions. The urban gain conditions share sources.",
        "",
        "| ESC model | Repair side | Matched change (pp) | Redirected change (pp) | Joint endpoint |",
        "|---|---|---:|---:|---|",
    ]
    for k, label in MODELS.items():
        for side in ("writer", "reader"):
            b = s["ESC"][k][side + "_minus_original"]
            lines.append(
                f"| {label} | {side} | {interval(b['matched_pair'])} | {interval(b['redirect_pair'])} | {'met' if b['passes_joint_endpoint'] else 'unmet'} |"
            )
    inter = s["ESC"]["Qwen_minus_MiDasheng_reader_preference"]["redirect_pair"]
    lines += [
        "",
        f"The paired Qwen-minus-MiDasheng interaction in redirected accuracy (reader minus writer) was {interval(inter)} pp. The respective within-backbone reader-minus-writer differences were {interval(s['ESC']['qwen']['reader_minus_writer']['redirect_pair'])} and {interval(s['ESC']['dasheng']['reader_minus_writer']['redirect_pair'])} pp. A positive interaction alone does not establish the two individual preferences. [Per-seed scores](by_seed.csv) · [All paired intervals](summary.json)",
        "",
        "## Prospective follow-ups",
        "",
        "New natural recordings use source-video-disjoint development and test partitions. Each backbone and task must pass a full-audio versus text-only development gate before its test split can be used. Identity follow-ups use event stems absent from writer training. Temporal follow-ups reverse the requested order of two annotated, nonoverlapping sounds in the same unmodified clip. The limited number of videos makes the resulting intervals exploratory. [Specification](fresh_protocol.txt)",
        "",
        "| Task | Dev / test videos reserved | Model | Full / text paired (%) | Single accuracy gain (pp) | Gate |",
        "|---|---:|---|---:|---:|---|",
    ]
    for t, m in manifest.items():
        for k, label in MODELS.items():
            g = fresh[k]["gate"][t]
            lines.append(
                f"| {t} | {len(m['dev'])} / {len(m['test'])} | {label} | {100 * g['full']['pair'][0]:.1f} / {100 * g['text']['pair'][0]:.1f} | {interval(g['gain']['followup'])} | {'passed' if g['passed'] else 'failed'} |"
            )
    lines += [
        "",
        "| Eligible test | Model | Full follow-up (%) | Original matched / follow-up (%) | Writer matched / follow-up (%) | Reader matched / follow-up (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k, label in MODELS.items():
        for t, b in fresh[k]["test"].items():
            cells = [
                " / ".join(f"{100 * b[arm][m][0]:.1f}" for m in ("matched", "followup"))
                for arm in ("original", "writer", "reader")
            ]
            lines.append(
                "| "
                + " | ".join(
                    [t, label, f"{100 * b['full']['followup'][0]:.1f}", *cells]
                )
                + " |"
            )
    lines += [
        "",
        "Fresh-test columns report single-question accuracy with both layouts equally weighted. Every matched/follow-up read within an arm uses the same memory. Natural order and presence results have different estimands. [Gate, test and per-seed estimates](fresh_summary.json) · [Stimulus manifest](fresh.json)",
        "",
        "## Replay",
        "",
        "Use the existing pinned Qwen and MiDashengLM environments and restored study waveforms. Point MAI_MODEL_DIR to the pinned local Qwen checkpoint. The preparation script restores fresh clips from the pinned DESED shards and strong-label TSV. The queue runs one GPU program at a time, stopping on a failing command. Each completed arm has a validated checkpoint for a safe restart.",
        "",
        "    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python final_event_k4/repair/prepare_fresh.py",
        '    final_event_k4/repair/run_queue.sh "$GPU_ID"',
        "    OPENBLAS_NUM_THREADS=1 .venv/bin/python final_event_k4/repair/report.py",
        "",
    ]
    pool_lines = [
        "## Exploratory pooled-audio control",
        "",
        "The unchanged native reader receives four or sixteen temporal averages of projected audio. No event classifier or additional training is used. The four-vector setting matches the writer's slot count. These comparisons were specified after seeing the prospective repair scores. [Control specification](pool_protocol.txt)",
        "",
        "| Model | Task | Original K=4 | Pooled K=4 | Pooled K=16 | Pooled K=4 minus original (pp) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k, label in MODELS.items():
        path = OUT / k / "pool_control.json"
        if path.exists():
            for t, b in json.loads(path.read_text()).items():
                old = fresh[k]["test"][t]["original"]["followup"][0]
                pool_lines.append(
                    f"| {label} | {t} | {100 * old:.1f} | {100 * b['pool4']['followup'][0]:.1f} | {100 * b['pool16']['followup'][0]:.1f} | {interval(b['pool4_minus_original']['followup'])} |"
                )
    lines[lines.index("## Replay") : lines.index("## Replay")] = pool_lines + [
        "",
        "The recomputed Qwen original reader differed from the preceding experiment on 16 of 16,512 choices across domains and seeds. The previous ESC writer evaluated four stems in a batch including paraphrases. The present evaluation writes two canonical stems together and uses its own recomputed baseline for every contrast. MiDashengLM reproduced all corresponding decisions and hashes.",
        "",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
