"""A fixed question bank about properties of a sound, shared by all files."""
PROPERTIES=(
    'a narrow high tone', 'a deep sustained rumble',
    'a very rapid pulse', 'a regular beat',
    'a sudden sharp onset', 'a long gradual fade',
    'several sounds in succession', 'a sound repeated many times',
    'a clear change in pitch', 'a brief hollow impact',
    'a thin ringing sound', 'an irregular crackle',
    'a rough scraping texture', 'a breathy hiss',
    'a steady low buzz', 'two different pitches together',
    'a sound that seems close to the microphone', 'a faint background sound',
    'a sound with an echo', 'a lot of activity in the distance',
    'a mechanical noise', 'a human vocal sound',
    'an animal call', 'a musical passage',
    'something passing by', 'a noise made by air moving',
    'a sound made by liquid', 'something moving across a surface',
    'several people together', 'a rhythm made by movement',
    'a loud burst of noise', 'a sound continuing without a break')
QUESTIONS=tuple('Can you hear '+term+'?' for term in PROPERTIES)
assert len(set(QUESTIONS))==len(QUESTIONS)==32


def config():
    return dict(start='response',warm=12,keep=[0,24,48],steps=48,probes=len(QUESTIONS),
                rate=.018,cycles=6,seed=2026121442,temperature=4.,change=2.,weight=.1)


def batches(scores,steps,seed):
    """Permute ranks independently in the four bands on each pass."""
    import random
    rnd=random.Random(seed)
    n=len(scores)
    assert n==32 and steps%(n//4)==0
    order=sorted(range(n),key=lambda i:(scores[i],i))
    for _ in range(steps//8):
        groups=[order[k:k+8] for k in range(0,n,8)]
        for group in groups:rnd.shuffle(group)
        yield from zip(*groups,strict=True)
