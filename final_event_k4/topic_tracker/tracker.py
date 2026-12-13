"""Incremental discourse state for binary event-presence queries. No event list is passed at inference."""
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0,str((Path(__file__).resolve().parent.parent/'referent_route')))
import resolver as previous

def words(s):
    return previous.norm(s).replace("n't"," not").replace("’","'")

def rx(pat,s):
    return re.search(r'\b(?:'+pat+r')\b',s)

# Additional aliases compiled from the prior project's vocabulary and its old dialogue material.
# An unrecognized named question can still serve as an antecedent, represented by its original text.
ALIASES={
    'Walk_and_footsteps':r'footsteps?|footfalls?|walking', 'Speech':r'speech|somebody talking|someone speaking',
    'Male_speech_and_man_speaking':r'male voices?|male speech|(?:a |the )?man (?:talking|speaking)',
    'Female_speech_and_woman_speaking':r'female voices?|female speech|(?:a |the )?woman (?:talking|speaking)',
    'Chink_and_clink':r'clink(?:ing|s)?', 'Dishes_and_pots_and_pans':r'dishes|pots and pans|cookware',
    'Coin_(dropping)':r'coin(?:s)? (?:drop\w*|fall\w*)','Cutlery_and_silverware':r'cutlery|silverware',
    'Whoosh_and_swoosh_and_swish':r'(?:whoosh|swoosh|swish)(?:ing|es)?', 'Thump_and_thud':r'(?:thud|thump)(?:s|ding|ing)?',
    'Traffic_noise_and_roadway_noise':r'traffic(?: noise)?', 'Water_tap_and_faucet':r'faucet|water tap',
    'Sliding_door':r'sliding door|door slid(?:e|ing)', 'Keys_jangling':r'keys (?:jingl|jangl)ing',
    'Tap':r'tapping|taps?', 'Pour':r'pour(?:ing|ed)?', 'Tick':r'tick(?:ing)?',
    'Slam':r'slam(?:s|med|ming)?','Shatter':r'shatter(?:ing|ed)?','Hiss':r'hiss(?:ing|es)?',
    'Crackle':r'crackling','Rattle':r'rattling','Squeak':r'squeak(?:ing|s|y)?',
    'Water_drops':r'water droplets?', 'Meow':r'meowing|cat meow','Bark':r'barking|dog bark',
    'Vehicle_horn_and_car_horn_and_honking':r'car horn|honking',
    'Bird':r'birds?|birdsong', 'Telephone':r'telephone', 'Toilet_flush':r'toilet flush(?:ing)?',
}
EXTRA=[(k,re.compile(r'\b(?:'+v+r')\b')) for k,v in ALIASES.items()]
def named(s):
    hits=[(len(m[0]),k) for k,pattern in EXTRA for m in pattern.finditer(s)]
    old=previous.explicit(s)
    if old and old not in {'Run'}:
        # Respect multiword entries such as sliding door in preference to door.
        hits.append((len(old.replace('_',' ')) if '_' not in old else max((len(m[0]) for k,p in previous.lexicon if k==old for m in p.finditer(s)),default=1),old))
    return max(hits,default=(0,None))[1]

ORD=[r'first|1st|opening|initial|original|earliest|started (?:off |out )?with|began with|at the (?:very )?(?:start|beginning)',
     r'second|2nd|number two',r'third|3rd|number three',r'fourth|4th|number four',r'fifth|5th|number five',r'sixth|6th|number six']
def ordinal(s,n):
    if rx(r'penultimate|second to last',s):return n-2
    for i,p in enumerate(ORD):
        if rx(p,s):return i
    if rx(r'final|last of (?:those|the|our)|last (?:one |sound |topic )?(?:on|in) (?:that|our|the) list',s):return n-1
    if n%2==1 and rx(r'middle|midpoint|halfway|central',s):return n//2
    return None

def inverted(q):
    s=words(q)
    s=re.sub(r'\b(?:not sure|not certain|no matter|whether or not)\b','',s)
    return bool(previous.negative.search(s) or rx(r'absence|undetectable|not (?:present|audible|there|heard|hear)|ruled out|missing|unheard|none of|free from|no (?:evidence|hint|sign|trace|sound)|not pick up',s))

@dataclass
class Topic:
    turn:int
    question:str
    label:str|None
    negative:bool

class Tracker:
    def __init__(self):
        self.topics=[]
        self.visits=[]
        self.answers=[]
        self.by_label={}
    def absolute(self,i):
        return i if i is not None and 0<=i<len(self.topics) else None
    def recent(self,back=0):
        return self.visits[-1-back] if len(self.visits)>back else None
    def select(self,q):
        s=words(q);n=len(self.topics)
        # A named event following 'before / after' is a landmark. It is not automatically the subject.
        rel=re.search(r"\b(before|prior to|preceding|after|following|subsequent to|ahead of|preceded|followed)\b",s)
        if n and rel:
            tail=s[rel.end():]
            anchor=self.by_label.get(named(tail))
            if anchor is None:anchor=ordinal(tail,n)
            if anchor is None and rx(r'that|it|this',tail):anchor=self.recent()
            if anchor is not None:
                step=-1 if rel[1] in ('before','prior to','preceding','ahead of','preceded') else 1
                return self.absolute(anchor+step),True,'relative'
        if n and rx(r'between|sandwiched',s):
            anchors=[self.by_label[l] for l in self.by_label if self.topics[self.by_label[l]].label and
                     rx(re.escape(l.replace('_',' ').lower()),s)]
            if len(anchors)==2 and abs(anchors[0]-anchors[1])==2:
                return sum(anchors)//2,True,'between'
            if n==3:return 1,True,'between'
        if n and rx(r'(?:said|answered) (?:yes|no) (?:to|about)',s):
            v=bool(rx('yes',s))
            selected=next((role for role,answer in reversed(list(zip(self.visits,self.answers))) if role is not None and answer==v),None)
            return selected,True,'response'
        label=named(s)
        if label is not None:
            if label in self.by_label:return self.by_label[label],False,'named'
            return label,False,'new'
        if n:
            index=ordinal(s,n)
            if index is not None:return self.absolute(index),True,'ordinal'
            if rx(r'two (?:questions|turns) ago|couple of (?:questions|turns) ago',s):return self.recent(1),True,'history'
            if rx(r'previous (?:topic|subject)|other (?:one|topic)|switch back',s):
                last=self.recent()
                return next((r for r in reversed(self.visits) if r is not None and r!=last),None),True,'previous'
            if rx(r'it|that|this|them|those|that one|same|again|still|just (?:asked|mentioned|discussed)|last (?:topic|sound|one|thing)|any (?:trace|hint|sign)|even faintly',s):
                return self.recent(),True,'focus'
        return None,False,'unknown'
    def resolve(self,q):
        role,dep,kind=self.select(q);inv=inverted(q)
        if kind=='new':return q,None,role,inv,False,kind
        if role is None:return q,None,None,inv,False,kind
        topic=self.topics[role]
        if not dep:return q,topic.turn,topic.label,inv,False,kind
        if inv==topic.negative:standalone=topic.question
        elif topic.label:
            noun=topic.label.replace('_',' ').split('(')[0].lower().strip()
            standalone=f"Is the sound of {noun} {'absent from' if inv else 'audible in'} the recording?"
        else:
            standalone=f'Would the answer to this question be no: {topic.question}'
        return standalone,topic.turn,topic.label,inv,True,kind
    def observe(self,q,answer):
        role,dep,kind=self.select(q)
        if kind=='new' or (kind=='unknown' and not dep):
            label=role if kind=='new' else None
            role=len(self.topics)
            self.topics.append(Topic(len(self.visits),q,label,inverted(q)))
            if label:self.by_label[label]=role
        self.visits.append(role);self.answers.append(bool(answer))
