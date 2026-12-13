"""Report equal-video sampling estimates, annotation disagreement and certificate noncoverage."""
import argparse
import json
import math
from intake import OUT

def wilson(y,n):
    if not n:return None
    z=1.959963984540054
    p=y/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    rad=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,mid-rad),min(1.,mid+rad)]


def rates(rows,denom):
    audible=[a for a in rows if a["domain"]=="AUDIO"]
    endpoints={"audio":(len(audible),len(rows)),
               "audio_reuse":(sum(a["route"]=="REUSE" for a in audible),len(rows)),
               "reuse_given_audio":(sum(a["route"]=="REUSE" for a in audible),len(audible)),
               "new_property_given_audio":(sum(a["route"]=="DETAIL" for a in audible),len(audible)),
               "new_subject_given_audio":(sum(a["route"]=="NEW" for a in audible),len(audible)),
               "unclear_given_audio":(sum(a["route"]=="UNCLEAR" for a in audible),len(audible))}
    missing=denom-len(rows)
    out={}
    for k,(n,d) in endpoints.items():
        all_eligible=d+missing
        out[k]=dict(n=n,assessed=d,rate=(n/d if d else None),wilson95=wilson(n,d),
                    missing_upper_bound=missing,
                    possible_fraction=([n/all_eligible,(n+missing)/all_eligible] if all_eligible else None))
    return out


def main(add_witness):
    orig=json.loads((OUT/"random_audit.json").read_text())["rows"]
    first={r["key"]:dict(domain=r["domain"],route=r["action"]) for r in orig}
    results={"independent_model_review":rates(list(first.values()),len(first))}
    if add_witness:
        rows=json.loads((OUT/"structured_test.json").read_text())["rows"]
        valid={r["key"]:r["labels"] for r in rows if r["key"] in first and r["labels"]}
        agree=[v for k,v in valid.items() if v["domain"]==first[k]["domain"] and v["route"]==first[k]["route"]]
        results["validated_certificates"]=rates(list(valid.values()),len(first))
        results["agreed_domain_and_route"]=rates(agree,len(first))
    target=OUT/("incidence_all_raters.json" if add_witness else "incidence_first_rater.json")
    target.write_text(json.dumps(dict(n=len(first),unit="uniform test-pool video, one random noninitial question",
                 interval="Wilson, conditional on this reader's determinate labels; missing-label ranges separately",
                 endpoints=results),indent=2)+"\n")
    for name,r in results.items(): print(name,r["audio"],r["reuse_given_audio"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--structured",action="store_true")
    main(p.parse_args().structured)
