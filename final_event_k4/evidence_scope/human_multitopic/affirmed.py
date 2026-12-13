"""Verify explicit positive reports in earlier history separately from topics the participants asked about."""
import json,sys
from collections import Counter
from screen import HERE,read,digest,write_fixed


def run():
    eligible=read(HERE/"eligibility.json")["rows"]
    bank=read(HERE/"packets.json")["packets"]
    cases={v["id"]:(k,v) for k,v in eligible.items()}
    keys=sorted(cases)
    groups={}
    for line in (HERE/"affirmed_review.txt").read_text().splitlines():
        idx,text=line.split(" | ",1);i=keys[int(idx)-1];k,v=cases[i]
        assert v["form"].isupper() and k not in groups
        p=bank[i];evidence=[]
        for phrase in text.split(" / "):
            if phrase=="-":continue
            n,quote=phrase.split(" ",1);n=int(n)
            assert 1<=n<len(p) and quote in p[n-1][1],(k,phrase)
            evidence.append(dict(previous_turn=n,observer_quote=quote))
        groups[k]=dict(n=len(evidence),evidence=evidence)
    assert groups.keys()=={k for k,v in eligible.items() if v["form"].isupper()}
    out=dict(eligibility=digest(HERE/"eligibility.json"),packet_sha=digest(HERE/"packets.json"),
             review=digest(HERE/"affirmed_review.txt"),rows=groups,
             note="Single model-reviewer retrospective lower count of distinct prior sounds positively reported by the observer. Conditional, uncertain, visually implied and denied targets are not counted. Speaker qualifications about what words mean need not invalidate reported speech. Acoustic truth has not been verified. Each quote refers to the answer of its numbered exchange.")
    write_fixed(HERE/"affirmed.json",out)
    print(Counter(min(v["n"],3) for v in groups.values()))

if __name__=="__main__":run()
