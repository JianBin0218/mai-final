"""Generate every new table cell and data label directly from the two CPU audits."""
from pathlib import Path
import gzip
import json

HERE=Path(__file__).resolve().parent
D=HERE.parents[1]/"answer_binding"
NAMES=dict(qwen="Qwen",dasheng="MiDasheng")
SETS=dict(ESC="ESC-50",Urban="Urban")
SEEDS=(17,23,41)


def pct(x):
    return f"{x*100:.1f}"


def ci(v):
    return pct(v[0]) + r" \,[" + pct(v[1]) + ", " + pct(v[2]) + "]"


def line(*cells):
    return " & ".join(map(str,cells))+r"\\"


def load(path):
    return json.loads(path.read_text())


def example():
    batch=json.loads(gzip.decompress((D/"qwen/ESC-00.json.gz").read_bytes()))
    c=batch["clips"][0]
    info=load(D/"design.json")["clips"][0]
    assert c["path"]==info["path"] and info["bits"]==[1,0,1,0]
    assert info["stems"]==["Can you hear a vacuum cleaner?", "Can you hear a crow cawing?",
                            "Can you hear an airplane?", "Can you hear water dripping?"]
    s=c["states"][0]
    assert s["seed"]==17 and s["w"]==0
    for o in (0,1):
        for t in (2,3):
            for arm in ("original","edit","sham"):
                a,b=s["logits"][arm][f"canonical/{t}/{o}"]
                assert ((b>a)==bool(o))==(arm!="edit")


def generate():
    example()
    charts,counts,seed,readout,polarity,identity,aux=[],[],[],[],[],[],[]
    margins=[]
    i=0
    for key,dataset in SETS.items():
        for model,name in NAMES.items():
            data=load(D/model/"summary.json")[key]
            audit=load(D/model/"recount.json")[key]
            e=data["estimates"]
            a=audit["estimates"]
            first=dataset if model=="qwen" else ""
            assert abs(e["diff_joint"][0]-a["gap"][0])<1e-12
            labels=lambda *keys:[pct(e[k][0]) for k in keys]
            charts.append(r"\rowlabel{"+str(i)+"}{"+name+"}{"+dataset+"}")
            for j,k in enumerate(("edit_joint","sham_joint","original_both","full_both")):
                charts.append(r"\markCI{"+"}{".join(map(str,[i,j//2,j%2,*map(pct,e[k])]))+"}")
            i+=1
            counts.append(line(first,name,data["layouts"],data["counts"]["edit_joint"],
                data["counts"]["sham_joint"],ci(e["diff_joint"]),*labels("diff_reverse","diff_cross","diff_strict")))
            readout.append(line(first,name,data["eligible"]//3,
                *labels("ridge_native_flip","ridge_flip","ridge_original","ridge_edit","ridge_center")))
            polarity.append(line(first,name,*labels("full_present_correct","full_absent_correct",
                "present_axis_truth","absent_axis_truth"),ci(e["diff_present_donor"]),ci(e["diff_absent_donor"])))
            identity.append(line(first,name,*labels("full_identity","original_identity","edit_identity",
                "edit_identity_flip","sham_identity_flip")))
            aux.append(line(first,name,*labels("canonical_axis_truth","axis_both","diff_own"),
                pct(a["gap_from0"][0]),pct(a["gap_from1"][0])))
            ext=load(D/model/"margins.json")[key]
            x=ext["estimates"]
            margins.append(line(first,name,*(f"{x[k][0]:.2f}" for k in ("edit_common","edit_contrast")),
                *(pct(x[k][0]) for k in ("original_rank","edit_rank","full_rank"))))
            for s in SEEDS:
                est=data["seeds"][str(s)]
                seed.append(line(first if s==17 else "",name if s==17 else "",s,
                    *(pct(est[k]) for k in ("edit_joint","sham_joint","diff_joint","ridge_center"))))
    for key,rows in dict(chart=charts,joint=counts,seeds=seed,readout=readout,
                         polarity=polarity,identity=identity,aux=aux,margins=margins).items():
        (HERE/f"{key}_rows.tex").write_text("\n".join(rows)+"\n")


if __name__=="__main__":
    generate()
