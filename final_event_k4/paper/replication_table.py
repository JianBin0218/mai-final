"""Typeset the prespecified two-query contrasts directly from the audited replication."""


def write_table(summary, output):
    values = summary["estimates"]
    per_seed = summary["by_seed"]
    keys = ["routed", "native", "pool_only", "blind"]
    lines = [
        r"\begin{table}[t]\centering\small",
        r"\begin{tabular}{lrrrr}\toprule",
        r"Seed & Route & Native & Pool & Blind\\\midrule",
    ]
    for s, row in per_seed.items():
        lines.append(
            s + " & " + " & ".join(f"{100 * row[k]:.1f}" for k in keys) + r"\\"
        )
    lines.extend(
        [
            r"\midrule",
            "Mean & "
            + " & ".join(f"{100 * values[k][0]:.1f}" for k in keys)
            + r"\\\bottomrule",
            r"\end{tabular}",
            r"\caption{Prospective same-memory replication on 112 new urban recordings. Both events have an ESC-trained readout, so pooling can answer every query. Values are single-question accuracy (\%).}\label{tab:replication}\end{table}",
        ]
    )

    def effect(m):
        v, lo, hi = values[m]
        return f"{v * 100:+.1f} pp (95\\% interval {100 * lo:+.1f} to {100 * hi:+.1f})"

    lines.append(r"\paragraph{Independent confirmation of the readout rule.}")
    lines.append(
        "After designing the route, we fixed a new sample in which the acoustic baseline can answer both events. We excluded all 160 earlier urban parents as well as the original exclusion inventory. The remaining eligible sources support a dog-bark and idling-engine query pair. We took up to three independent engine parents per fold and paired them with a dog and two distinct non-target foreground classes. Twenty-eight new quartets yield 112 equal-level mixtures and 224 written states per seed. Every state is queried about both events and in both layouts."
    )
    lines.append(
        r"Table~\ref{tab:replication} compares the complete two-query workloads. The routed change relative to the native reader is "
        + effect("routed_minus_native")
        + ", and its change relative to pooled audio with ridge is "
        + effect("routed_minus_pool_only")
        + "."
    )
    d = summary["by_new_event"]
    lines.append(
        "With the engine as the independent follow-up, routed workload accuracy is "
        + f"{100 * d['engine_idling']['routed'][0]:.1f}\\%; with the dog as the follow-up it is {100 * d['dog_bark']['routed'][0]:.1f}\\%. "
        + r"These directions share recordings. Intervals resample quartets within the ten folds and condition on the three fitted seeds. The last fold has just one eligible quartet. We report both prespecified contrasts without a multiplicity correction."
    )
    dog_gain=100*d["dog_bark"]["routed_minus_native"][0]
    engine_gain=100*d["engine_idling"]["routed_minus_native"][0]
    lines.append(f"The gain over always using the native reader is {dog_gain:.1f} pp for the dog follow-up and {engine_gain:.1f} pp for the engine follow-up. The overall interval against the pooled classifier includes zero. This comparison was not designed as an equivalence test.")
    output.write_text("\n".join(lines) + "\n")
