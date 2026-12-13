"""Render the paired primary outcome with recording-quartet bootstrap intervals."""
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
doc = r"""\documentclass[border=5pt]{standalone}
\usepackage[T1]{fontenc}\usepackage{lmodern}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.17}
\definecolor{blueink}{HTML}{165C88}
\definecolor{orangeink}{HTML}{A34B13}
\definecolor{grayink}{HTML}{4B5563}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.45cm},
 width=7.0cm,height=5.5cm,xmin=-.17,xmax=1.17,ymin=0,ymax=100,xtick={0,1},
 xticklabels={Same event,Other event},ytick={0,20,40,60,80,100},
 tick label style={font=\small},title style={font=\bfseries},axis x line*=bottom,axis y line*=left,
 axis line style={gray!60},ymajorgrids,grid style={gray!18},tick align=outside,
 legend style={draw=none,font=\small,legend columns=3},legend to name=methodlegend]
"""
def main():
    results=json.loads((ROOT/"summary.json").read_text())
    tex=doc
    for i,(domain,title) in enumerate((("ESC","ESC-50 controlled mixtures"),("DESED","DESED real recordings"))):
        tex+=r"\nextgroupplot[title={"+title+r"}"+(r",ylabel={Both recordings correct (\%)}" if i==0 else "")+"]\n"
        m=results[domain]["metrics"]
        for arm,legend,color,mark,shift in (("targeted","Question-aware writer","blueink","*",-.025),("followup","Follow-up training","orangeink","square*",0),("blind","Audio-only writer","grayink","triangle*",.025)):
            coords=[]
            for x,mode in enumerate(("matched","redirect")):
                key=arm if arm=="blind" else arm+"_"+mode
                info=m[key]["paired"];y=info["estimate"]*100
                lo,hi=[k*100 for k in info["ci95"]]
                coords.append(f"({x+shift:.3f},{y:.3f}) += (0,{hi-y:.3f}) -= (0,{y-lo:.3f})")
            style="dashed" if arm=="blind" else "solid"
            tex+=r"\addplot+[color="+color+",mark="+mark+",mark options={solid,fill="+color+"},thick,"+style+r",error bars/.cd,y dir=both,y explicit] coordinates {"+" ".join(coords)+"};\n"
            if i==1: tex+=r"\addlegendentry{"+legend+"}\n"
    tex+=r"""\end{groupplot}
\node[anchor=north] at ($(group c1r1.south east)!.5!(group c2r1.south west)+(0,-0.85cm)$) {\pgfplotslegendfromname{methodlegend}};
\end{tikzpicture}\end{document}"""
    tex=tex.replace(r"\usepgfplotslibrary",r"\usetikzlibrary{calc}"+"\n"+r"\usepgfplotslibrary")
    dest=ROOT/"figure.tex"; dest.write_text(tex)
    temp=ROOT.parent/"tmp"/"query-transfer-tex";temp.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,TMPDIR=str(temp),TEXMFVAR=str(temp/"texmf-var"))
    for _ in range(2):
        subprocess.run(["pdflatex","-interaction=batchmode","-halt-on-error","-output-directory",str(temp),str(dest)],cwd=temp,env=env,check=True,stdout=subprocess.DEVNULL)
    (ROOT/"query_transfer.pdf").write_bytes((temp/"figure.pdf").read_bytes())
if __name__=="__main__": main()
