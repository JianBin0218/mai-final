"""Test cached requests with a one-way reader and inspect every physical read."""
from hashlib import sha256
from itertools import product
from byte_session import ByteSession
from suffix import LENGTH,cutoff,decision


class OneWay:
    def __init__(self,blocks):
        self.blocks=list(blocks)
        self.reads=[]

    def read(self,n):
        self.reads.append(n)
        return self.blocks.pop(0)


def run():
    n=0
    for model,size in LENGTH.items():
        half=size//2
        a,b=bytes([13])*half,bytes([210])*half
        t=cutoff(model)
        for order,mode in product((0,1),('fixed','switch')):
            for triggers in product((True,False),repeat=4):
                src=OneWay([a,b])
                s=ByteSession(src,model,mode)
                whole=False
                for j,trigger in enumerate(triggers):
                    # Include exact ties as triggers and exact thresholds as stops.
                    first=[0.,0.] if trigger else [t,0.]
                    last=[-4.,6.]
                    seen=[]
                    def score(raw):
                        seen.append(raw)
                        return first if raw==a else last
                    old=whole
                    whole|=trigger
                    z=s.binary(score,order)
                    check_first=mode=='fixed' or not old
                    use_full=trigger or not check_first
                    expected=([a] if check_first else [])+([a+b] if use_full else [])
                    assert seen==expected and len(seen)==z['evaluations']
                    assert z['first']==(decision(first,order) if check_first else None)
                    assert z['result']==decision(last if use_full else first,order)
                    assert z['bytes_used']==len(seen[-1])
                    assert z['sha256_used']==sha256(seen[-1]).hexdigest()
                    assert z['bytes_read']==half*((j==0)+(not old and whole))
                    assert z['bytes_cached']==half*(1+whole) and src.reads==[half]*(1+whole)
                z=s.word(lambda raw:dict(text='yes',ids=[1],ended=False) if raw==a+b else None)
                assert z['answer']=='yes' and z['bytes_read']==(0 if whole else half)
                assert src.reads==[half,half] and z['sha256_used']==sha256(a+b).hexdigest()
                assert s.binary(score,order)['bytes_read']==0
                n+=1
        for short in ([a[:-1]],[a,b[:-1]]):
            try:ByteSession(OneWay(short),model).binary(lambda x:[0.,0.],0)
            except ValueError:pass
            else:raise AssertionError('Accepted incomplete bytes')
        stopped=OneWay([a])
        s=ByteSession(stopped,model)
        assert s.binary(lambda x:[t,0.],1)['bytes_read']==half
        assert s.binary(lambda x:[t,0.],1)['bytes_read']==0
        assert stopped.reads==[half]
    print(n,'one-way sessions verified, including strict cutoffs, tied scores and a full word request.')


if __name__=='__main__':run()
