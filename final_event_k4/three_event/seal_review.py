"""Persist the pre-inference, language-only adjudication and raw source choices."""
import json
from pathlib import Path
D=Path('final_event_k4/three_event')
def main():
    docs={}
    for s in (D/'review_descriptive.tsv').read_text().splitlines():
        g,intro,c,*tags=s.split()
        assert len(tags)==4
        docs[g]=dict(intro=intro,descriptive=dict(candidate=int(c),tags=' '.join(tags)))
    for s in (D/'review_references.tsv').read_text().splitlines():
        g,c,*tags=s.split()
        assert len(tags)==4
        docs[g]['reference']=dict(candidate=int(c),tags=' '.join(tags))
    assert len(docs)==20 and all('reference' in d for d in docs.values())
    p=D/'language_review.json';body=json.dumps(docs,indent=2)+'\n'
    if p.exists():assert p.read_text()==body
    else:p.write_text(body)
if __name__=='__main__':main()
