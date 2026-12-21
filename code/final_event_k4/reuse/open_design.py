"""Independent test of changing the response space, without a new record."""
import os
from worker import A,K,D,C
from design import sha,read,SEEDS
from sources import freeze
from crowd_design import stamp as binary_stamp

INSTRUCTION='\nAnswer with a single English word or number. Output only the answer.'
LIMIT=8
NAMES=['open_data.py','open_design.py','open_prompts.json','open_references.json',
       'open_score.py','open_report.py','generate.py','test_open.py','OPEN.md']


def protocol():
    return dict(from_binary=binary_stamp(),inputs={n:sha(A/n) for n in NAMES},seeds=list(SEEDS),limit=LIMIT,
        instruction=INSTRUCTION,primary='direct',comparison='any',tolerance_pp=5)


def stamp():
    assert read(A/'open_lock.json')==protocol()
    return sha(A/'open_lock.json')


if __name__=='__main__':
    freeze(A/'open_lock.json',protocol())
    print('Frozen open-response check',stamp())
