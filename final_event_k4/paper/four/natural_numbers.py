"""Generate both natural-recording tables from the independent evaluation and its dated lock."""
import hashlib


def render(base,research,change,bracket):
    folder = research/"evidence/natural"
    lock = base.data(folder/"lock.json")
    result = base.data(folder/"results.json")
    assert hashlib.sha256((folder/"lock.json").read_bytes()).hexdigest()==result["lock"]
    assert (lock["recordings"],lock["pairs"],lock["stems"],lock["layouts"])==(100,50,400,2)
    assert lock["bootstrap"]["n"]==20000 and len(lock["seeds"])==6
    data = base.data(folder/"sources.json")
    assert len(data["support"])==472 and len(data["recordings"])==100
    history = base.data(folder/"development.json")
    labels = base.data(folder/"supervised.json")
    candidate = lock["choice"]
    assert result["decision"]["selected"]==history["objective"]==candidate
    assert candidate in ("direct","difference")
    fmt,row = base.fmt,base.row
    numbers = dict()
    comparisons,learning = [],[]
    for m,label in base.MODELS.items():
        study = result["models"][m]
        assert study["bootstrap"]==lock["bootstrap"] and study["objective"]==candidate
        p = study["provenance"]
        assert p["records"]==3700 and p["bytes_per_record"]==lock["models"][m]["bytes"]
        for stage in ("read","ingest"):
            archive = folder/f"{m}-test-{stage}.npz"
            assert hashlib.sha256(archive.read_bytes()).hexdigest()==p[stage]
        full = study["evaluation"]["full"]
        assert full["clusters"]==50 and full["recordings"]==100
        summary,contrasts = full["summary"],full["contrasts"]
        def put(key,value):
            path = f"{m}/natural/{key}"
            assert path not in numbers
            numbers[path] = value
        def rate(name,metric="redirect_pair"):
            return fmt(summary[name][metric]["mean"])
        def delta(tag,metric="redirect_pair",mode="crossed"):
            cell = contrasts[tag][metric]
            return change([cell["mean"],*cell[mode]])
        for k,metrics in summary.items():
            for metric in metrics:
                put(k+"/"+metric,rate(k,metric))
        for k,d in contrasts.items():
            for metric,cell in d.items():
                stem = k+"/"+metric
                put(stem,fmt(cell["mean"],2,True))
                for mode in ("groups","crossed"):
                    z = [cell["mean"],*cell[mode]]
                    put(stem+"/"+mode,bracket(z))
                    put(stem+"/"+mode+"/lower",fmt(z[1],2,True))
                    put(stem+"/"+mode+"/upper",fmt(z[2],2,True))
        for k,metrics in study["margin_error"].items():
            cell = metrics["difference"]
            put("error/"+k,fmt(cell["mean"],2,"-" in k))
            put("error/"+k+"/interval",bracket([cell["mean"],*cell["crossed"]]))
        put("teacher/epoch",history["models"][m]["stop"]["epoch"])
        put("labels/epoch",labels["models"][m]["stop"]["epoch"])
        put("teacher/gain",delta(candidate+"-wide"))
        put("teacher/P",rate(candidate))
        for subset in ("restricted","intact"):
            test = study["evaluation"][subset]
            lab = test["contrasts"]["labels-wide"]["redirect_pair"]
            put(subset+"/gain",change([lab["mean"],*lab["crossed"]]))
            for name in ("wide",candidate,"labels","labels_delta"):
                put(subset+"/"+name,fmt(test["summary"][name]["redirect_pair"]["mean"]))
        comparisons.append(row(label,rate("matched","match_pair"),
                        *(rate(k) for k in ("matched","native","text","quarter")),
                        r"\textbf{%s}"%rate("wide"),rate(candidate),rate("labels"),
                        delta("wide-matched","match_pair","groups"),delta("wide-matched","redirect_pair","groups")))
        learning.append(row(label,*(rate(k) for k in
                          ("wide","cal_wide","simple","direct","difference","labels","labels_delta")),
                          delta("difference-direct"),delta("labels_delta-labels")))
    base.output("prospective_rows",comparisons)
    base.output("training_rows",learning)
    return numbers
