"""Fixed, exploratory response-format sensitivity check for Phi's full-audio reader."""

import csv
import json

import torch
from tqdm import tqdm

from run_phi import OUT, PhiExperiment, run
from transfer import load_sets


def token_set(tokenizer, forms):
    variants = [tokenizer.encode(s, add_special_tokens=False) for s in forms]
    assert all(len(ids) == 1 for ids in variants), dict(zip(forms, variants))
    return sorted({v[0] for v in variants})


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    tqdm.monitor_interval = 0
    x = PhiExperiment()
    tok = x.proc.tokenizer
    labels = {
        "A": token_set(tok, ["A", " A"]),
        "B": token_set(tok, ["B", " B"]),
        "yes": token_set(tok, ["Yes", "yes", " Yes", " yes"]),
        "no": token_set(tok, ["No", "no", " No", " no"]),
    }
    rows = []
    for domain, clips in load_sets().items():
        for c in clips:
            a = x.audio(c["path"])
            stems = c["stems"]
            for mode in ("letters", "direct"):
                if mode == "letters":
                    first, second = labels["A"], labels["B"]
                    prompts = [s + run.SUFFIX[o] for o in (0, 1) for s in stems]
                else:
                    first, second = labels["yes"], labels["no"]
                    prompts = [s + "\nAnswer yes or no." for s in stems]
                x.head = x.m.lm.lm_head.weight[first + second].detach().contiguous()
                raw = x.read([a] * len(prompts), prompts)
                a_log = raw[:, : len(first)].logsumexp(1).tolist()
                b_log = raw[:, len(first) :].logsumexp(1).tolist()
                for j, (u, v) in enumerate(zip(a_log, b_log)):
                    t, o = j % 2, j // 2
                    yes = int((v > u) == bool(o)) if mode == "letters" else int(u > v)
                    rows.append(
                        dict(
                            domain=domain,
                            group=c["group"],
                            path=c["path"],
                            target=t,
                            truth=c["bits"][t],
                            other=c["bits"][1 - t],
                            layout=o,
                            mode=mode,
                            first_logsum=u,
                            second_logsum=v,
                            yes=yes,
                        )
                    )
        print("scored response formats", domain, flush=True)
    dst = OUT / "format_scores.csv"
    with dst.with_suffix(".part").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    dst.with_suffix(".part").replace(dst)
    (OUT / "format_tokens.json").write_text(json.dumps(labels, indent=2) + "\n")


if __name__ == "__main__":
    main()
