"""Serve independent prompts from one non-seekable, two-block audio record."""
import hashlib
from suffix import LENGTH,cutoff,decision,fetch


class ByteSession:
    """Cache at most one record. Questions and model state do not enter this cache."""

    def __init__(self,stream,model,mode='fixed'):
        if mode not in ('fixed','switch'):
            raise ValueError('Expected fixed or switch.')
        self.stream=stream
        self.mode=mode
        self.size=LENGTH[model]
        self.threshold=cutoff(model)
        self.raw=b''

    def _read(self,whole):
        target=self.size if whole else self.size//2
        while len(self.raw)<target:
            block=self.stream.read(self.size//2)
            if len(block)!=self.size//2:raise ValueError('Incomplete progressive record.')
            self.raw+=block
        return self.raw[:target]

    def _receipt(self,before,used):
        return dict(bytes_read=len(self.raw)-before,bytes_cached=len(self.raw),
                    bytes_used=len(used),sha256_used=hashlib.sha256(used).hexdigest())

    def binary(self,score,order):
        """score(blob) supplies the two raw option logits for the current prompt."""
        before=len(self.raw)
        first=None
        if before<self.size or self.mode=='fixed':
            used=self._read(False)
            first=decision(score(used),order)
        extra=first is not None and fetch(first['gap'],self.threshold)
        if first is None or extra:
            used=self._read(True)
            result=decision(score(used),order)
        else:result=first
        return dict(format='binary',answer=result['answer'],first=first,result=result,
                    threshold=self.threshold,evaluations=1+int(extra),**self._receipt(before,used))

    def word(self,generate):
        """Request the full record even if every earlier prompt stopped at the prefix."""
        before=len(self.raw)
        used=self._read(True)
        answer=generate(used)
        return dict(format='word',answer=answer['text'],tokens=answer['ids'],ended=answer['ended'],
                    method='direct',evaluations=1,**self._receipt(before,used))
