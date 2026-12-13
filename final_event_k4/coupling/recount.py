"""Independent integer tally for the primary outcomes and external check.

No code from the experimental implementations is imported. A complete switch
between the two memories changes the count of yes replies by exactly two.
"""
import csv
import gzip
import json
from pathlib import Path
import numpy as np

BASE=Path('final_event_k4/coupling')
POLICIES=('matched','agree','balanced','oppose','blind','reference')
SEEDS=(17,23,41,53,67,79)
MODELS=('qwen','dasheng')
SELS=('seq','overlap')

def load(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)

def yes(vals,o):
    # A wins ties. Order zero is yes then no.
    a,b=vals[o]
    return int(a>=b) if not o else int(b>a)

def writing_trial(raw,p,n,targets,o):
    count_pos=sum(yes(raw[p][j],o) for j in targets)
    count_neg=sum(yes(raw[n][j],o) for j in targets)
    gap=count_pos-count_neg
    return [int(gap==2),int(gap==-2),gap]

def transitions(raw,w,targets,o,b):
    totals=[sum(yes(state[j],o) for j in targets) for state in raw[w]]
    assert len(totals)==3
    return [int(v-totals[0]==(2 if not b else -2)) for v in totals[1:]]

def resample(X):
    n,s=X.shape
    g=np.random.default_rng(2026121202).multinomial(n,[1/n]*n,20000)
    t=np.random.default_rng(2026121203).multinomial(s,[1/s]*s,20000)
    sums=g@X
    return [float(X.mean()),*np.percentile(sums.sum(1)/(n*s),[2.5,97.5]),
            *np.percentile(np.sum(sums*t,axis=1)/(n*s),[2.5,97.5])]

def check_geometry(pr,ne,tp,o):
    # y[scalar origin][remainder origin], using the same target and layout.
    y11=yes(pr[0][tp],o)
    y00=yes(ne[0][tp],o)
    y01=yes(pr[1][tp],o)
    y10=yes(ne[1][tp],o)
    return [(y11-y01)+(y10-y00),(y11-y10)+(y01-y00),y11+y00-y10-y01]

def recount_group(cliplist,policy,s):
    n=0
    count=np.zeros(3,int)
    hits=np.zeros(2,int)
    geom=np.zeros(3,int)
    for c in cliplist:
        which=Path(c['path']).stem.split('-')[2]
        pos=[int(j) for j in which]
        assert len(pos)==2 and pos[0]<2<=pos[1]
        if policy=='reference':
            states=c['ref'][s]
            raw=states['core']
            base=[w[0] for w in raw]
        else:
            states=c['policy'][policy][s]
            base=states['core']
        assert states['seed']==SEEDS[s]
        for idx,(p,targets) in enumerate(zip(pos,([2,3],[0,1]))):
            other=1-p if idx==0 else 5-p
            for o in [0,1]:
                count+=writing_trial(base,p,other,targets,o)
                n+=1
                if policy=='reference':
                    for w,b in ((p,1),(other,0)):
                        hits+=transitions(raw,w,targets,o,b)
                    for j in targets:
                        geom+=check_geometry(raw[p],raw[other],j,o)
    assert n==16
    out=dict(F=count[0]/n,R=count[1]/n,S=(count[0]-count[1])/n,alignment=count[2]/(2*n))
    if policy=='reference':
        out.update(edit_joint=hits[0]/(2*n),sham_joint=hits[1]/(2*n),gain_joint=(hits[0]-hits[1])/(2*n),
                   P=geom[0]/(4*n),H=geom[1]/(4*n),interaction=geom[2]/(2*n))
        assert out['P']+out['H']==out['alignment']
    return out

def study(model):
    outcome={}
    source=BASE/model
    summary=load(source/'summary.json')['datasets']
    table={}
    with (source/'groups.csv').open() as f:
        for r in csv.DictReader(f):
            index=r['source'],r['timing'],int(r['group']),r['arm'],r['seed']
            assert index not in table
            table[index]=r
    for tag,num in [('FSD',64),('ESC',16)]:
        batches=[]
        for g in range(num):
            raw=load(source/'test'/f'{tag}-{g:02d}.json.gz')
            assert raw['model']==model and raw['tag']==tag and raw['group']==g
            batches.append(raw['clips'])
        for timing in SELS:
            results={}
            tally={}
            for arm in POLICIES:
                seeds=SEEDS[:3] if arm=='reference' else SEEDS
                allgroups=[]
                for g,clips in enumerate(batches):
                    current=[v for v in clips if v['path'].endswith('-'+timing+'.wav')]
                    row=[recount_group(current,arm,i) for i in range(len(seeds))]
                    for seed,a in zip(seeds,row):
                        obs=table[tag,timing,g,arm,str(seed)]
                        for k,x in a.items():
                            assert abs(float(obs[k])-x)<1e-9,(model,tag,timing,g,arm,seed,k)
                    allgroups.append(row)
                cols={k:np.array([[q[k] for q in group] for group in allgroups]) for k in allgroups[0][0]}
                count=16*num*len(seeds)
                tally[arm]=dict(n=count,F=round(cols['F'].mean()*count),R=round(cols['R'].mean()*count))
                results[arm]=cols
                if arm=='reference':
                    tally[arm].update(layouts=2*count,edit=round(cols['edit_joint'].mean()*2*count),
                                      sham=round(cols['sham_joint'].mean()*2*count))
            for a,b in [('agree','oppose'),('agree','balanced'),('balanced','oppose')]:
                results[a+'_minus_'+b]={'S':results[a]['S']-results[b]['S']}
            for arm,cols in results.items():
                for k,X in cols.items():
                    if k in ('S','gain_joint'):
                        np.testing.assert_allclose(resample(X),summary[tag][timing]['est'][arm][k],atol=1e-9)
            outcome[tag+'_'+timing]=tally
    return outcome

def domestic(model):
    source=BASE/model
    summary=load(source/'domestic_summary.json')['est']
    out={}
    batches=[load(source/'domestic'/f'{i:02d}.json.gz')['clips'] for i in range(32)]
    for arm in POLICIES:
        nseeds=3 if arm=='reference' else 6
        counts=np.zeros((32,nseeds,4),int)
        for g,clips in enumerate(batches):
            for s in range(nseeds):
                for index,c in enumerate(clips):
                    pos=int(index>=2)
                    if arm=='reference':
                        allstates=c['reference'][s]['core']
                        b=allstates[0]
                    else:
                        b=c['policy'][arm][s]['core']
                    for o in (0,1):
                        y=yes(b[pos][2],o)
                        n=yes(b[1-pos][2],o)
                        counts[g,s,0]+=int(y>n)
                        counts[g,s,1]+=int(y<n)
                        if arm=='reference':
                            for j in [1,2]:
                                counts[g,s,j+1]+=int(y and not yes(allstates[j][pos][2],o))
                                counts[g,s,j+1]+=int(not n and yes(allstates[j][1-pos][2],o))
        np.testing.assert_allclose(resample((counts[:,:,0]-counts[:,:,1])/8),summary[arm]['T'],atol=1e-9)
        f,r,e,u=map(int,counts.sum((0,1)))
        out[arm]=dict(F=f,R=r,n=32*nseeds*8)
        if arm=='reference':
            np.testing.assert_allclose(resample((counts[:,:,2]-counts[:,:,3])/16),summary[arm]['gain'],atol=1e-9)
            out[arm].update(edit=e,sham=u,layouts=32*nseeds*16)
    return out

def main():
    assert __debug__
    result={}
    for m in MODELS:
        result[m]=study(m)
        result[m]['domestic']=domestic(m)
        print('Independent counts and both kinds of interval verified.',m,result[m]['FSD_seq'])
    p=BASE/'counts.json'
    p.with_suffix('.part').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    p.with_suffix('.part').replace(p)

if __name__=='__main__':
    main()
