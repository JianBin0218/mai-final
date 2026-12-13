"""Draw the group-paired rewrite effects from two corpora in the paper."""
def figure(fsd, contrasts, names):
    series = []
    for index, (legend, marker, color, offset) in enumerate([
        ("FSD50K", "square*", "blue!70!black", .13),
        ("STARSS23", "*", "orange!80!black", -.13),
    ]):
        points = []
        for rank, model in enumerate(names):
            if index == 0:
                row = fsd[model, "B"]
                mean, lo, hi = [float(row[k]) for k in ("accuracy_delta", "accuracy_delta_lo", "accuracy_delta_hi")]
            else:
                row = contrasts[model, "B", "full_history", "raw_history", "accuracy"]
                mean, lo, hi = [float(row[k]) for k in ("delta", "lo", "hi")]
            points.append(f"({mean:.4f},{3-rank+offset:.2f}) += ({hi-mean:.4f},0) -= ({mean-lo:.4f},0)")
        series.extend([
            r"\addplot+[only marks,mark=" + marker + ",color=" + color +
            r",error bars/.cd,x dir=both,x explicit] coordinates {" + " ".join(points) + "};",
            r"\addlegendentry{" + legend + "}",
        ])
    return "\n".join([
        r"\begin{figure}[t]\centering\begin{tikzpicture}",
        r"\begin{axis}[width=.94\linewidth,height=4.3cm,scale only axis=false,",
        r"tick label style={font=\scriptsize},label style={font=\scriptsize},",
        r"ytick={1,2,3},yticklabels={Voxtral,MiDashengLM,Qwen2-Audio},ymin=.6,ymax=3.4,",
        r"xmajorgrids,xlabel={Resolved minus original accuracy (points)},",
        r"legend style={font=\scriptsize,draw=none,at={(.5,-.48)},anchor=north,legend columns=2}]",
        r"\draw[densely dashed,gray] (axis cs:0,.6) -- (axis cs:0,3.4);",
        *series, r"\end{axis}\end{tikzpicture}",
        r"\caption{Restating the second-event question at acoustic replay, with prior turns retained. "
        r"Paired 95\% intervals resample 17 dialogue/recording groups (FSD50K) or 16 rooms (STARSS23). "
        r"The checkpoints and writer seeds are the same across the two studies.}\label{fig:rewrite}",
        r"\end{figure}",
    ])

