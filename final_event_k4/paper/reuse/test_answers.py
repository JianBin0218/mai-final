"""Browser test for the public short-answer comparison and mixed-response links."""
import sys
from pathlib import Path


def check_words(page, width):
    tmp = Path(__file__).resolve().parent / 'build'
    if not page.evaluate('Boolean(db.words)'):
        return
    def in_bounds():
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'), width
    def select(view):
        page.locator('#views [data-key="human"]').click()
        page.locator('#humanNav [data-key="'+view+'"]').click()
    select('words')
    for m in ['qwen','dasheng']:
        page.locator('#models [data-key="'+m+'"]').click()
        # Derive the six groups in the browser without using Python score bits.
        assert page.evaluate(r"""() => {
          const numbers='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(' ');
          const norm=s=>{
            const value=s.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]+/gu,' ').trim();
            return numbers.includes(value)?String(numbers.indexOf(value)):value;
          };
          const rows=local().words.items;
          if(rows.length!==328||db.words.files.length!==164)return false;
          const counts=Object.fromEntries(db.words.codes.map(key=>[key,range(7).map(()=>[])]));
          let total=0;
          for(const [i,r] of rows.entries()){
            const ref=db.words.files[Math.floor(i/2)].refs[i%2].map(norm), orig=norm(r.full[0]);
            const ok=ref.includes(orig);
            if(ref.length!==3||r.matched.length!==24)return false;
            for(const [key,arr] of Object.entries(r)){
              for(const [text,hit,same,scored] of key==='matched'?arr:[arr]){
                total++;
                const n=norm(text);
                if(n!==scored||ref.includes(n)!==hit||(n===orig)!==same)return false;
                if(Object.hasOwn(counts,key)){
                  const t=ok?(n===orig?1:hit?2:3):(hit?6:n===orig?4:5);
                  counts[key][0].push(i);
                  counts[key][t].push(i);
                }
              }
            }
          }
          return total===328*31&&db.words.codes.every(key=>JSON.stringify(wordCounts(key))===JSON.stringify(counts[key]));
        }"""),(width,m)
        for i in range(3):
            page.locator('#wordMethod button').nth(i).click()
            sizes = page.evaluate('wordCounts(db.words.codes[wordCode]).map(x=>x.length)')
            for group,size in enumerate(sizes):
                el = page.locator('#wType'+str(group))
                assert el.is_disabled() == (size == 0)
                if not size:
                    continue
                el.click()
                assert page.locator('#wordChoice option').count()==size
                assert page.locator('.wordLine').count()==7
                page.locator('#wordBack').click()
                assert page.locator('#wordChoice').input_value()==str(size-1)
                assert page.evaluate("document.querySelector('.wordLine.primary b').textContent===local().words.items[wordItem][db.words.codes[wordCode]][0].trim() || local().words.items[wordItem][db.words.codes[wordCode]][0].trim()===''")
                in_bounds()
            page.locator('#wType0').click()
            page.locator('#wordChoice').select_option('327')
            assert not page.locator('#wordTriple').count()
            page.locator('#wordSeed').select_option('5')
            page.locator('#wordFirst').select_option('3')
            assert page.evaluate("document.querySelector('[data-method=matched] b').textContent===local().words.items[327].matched[23][0].trim()")
        page.reload()
        assert page.evaluate('wordCode===2&&wordItem===327&&seed===5&&wordInitial===3')
        if '--audio' in sys.argv:
            for which in ('wordPlay','wordSwap'):
                page.locator('#'+which).click()
                page.wait_for_function('document.getElementById("audio").readyState>=2', timeout=8000)
                expected=page.evaluate('db.words.files['+('163' if which=='wordPlay' else 'db.words.files[163].swap')+'].seconds')
                assert abs(page.locator('#audio').evaluate('a=>a.duration')-expected)<.02
        page.locator('#wordMethod button').first.click()
        page.locator('#wordChoice').select_option('159')
        prompt=page.locator('#wordStem').inner_text()
        page.locator('#wordTriple').click()
        assert prompt in page.locator('#sameRecord').inner_text()
        page.locator('#wordMore').click()
        assert page.locator('#wordStem').inner_text()==prompt
        page.locator('#language').click()
        page.locator('#wType4').click()
        page.reload()
        assert page.evaluate('wordFilter===4&&wordCode===0')
        in_bounds()
        page.screenshot(path=tmp/f'answers-{m}-{width}.png',full_page=True)
    print('Verified both models, 328 prompts and 20,336 individual answer strings at', width, flush=True)


def check_reference_choices(page,width):
    tmp = Path(__file__).resolve().parent/'build'
    page.goto((tmp.parent/'explorer.html').as_uri()+'#tab=words&m=dasheng&item=28&ties=low&lang=zh')
    page.wait_for_selector('#tieResult')
    assert page.locator('#tieStem').inner_text()=='What is making the rushing noise in the background?'
    assert page.evaluate("""() => {
      for(const m of ['qwen','dasheng']){
        const prev=model;
        model=m;
        const table=local().words.ties;
        for(const key of ['minimum','maximum']){
          const path=table[key],value=tieScores(path.key);
          if(!value.stats.every((f,i)=>Math.abs(f-path.stats[i])<1e-8))return false;
        }
        // Each admissible single-coordinate move preserves the lower envelope.
        const start=table.minimum, ties=db.words.ties.ids;
        let live=0;
        for(let j=0;j<ties.length;j++){
          let edited=false;
          for(let k=0;k<3;k++){
            if(String(k)===start.key[j])continue;
            const a=tieScores(start.key.slice(0,j)+k+start.key.slice(j+1)).stats;
            if(a.some((n,t)=>n<start.stats[t]-1e-8))return false;
            edited ||= a[0]>start.stats[0]+1e-8;
          }
          if(edited)live++;
        }
        if(live!==table.live.length)return false;
        model=prev;
      }
      return true;
    }""")
    assert '-6.10' in page.locator('#tieResult').inner_text()
    page.locator('#adjudicate').screenshot(path=tmp/f'reference-{width}.png')
    vals = []
    for k in range(3):
        page.locator('#tieVote'+str(k)).click()
        vals.append(page.evaluate('tieScores(tieKey).stats[0]'))
    assert all(abs((b-a)-100/328)<1e-10 for a,b in zip(vals,vals[1:]))
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    text=page.locator('#tieResult').inner_text()
    page.reload()
    assert text==page.locator('#tieResult').inner_text()
    page.locator('#tieHigh').click()
    assert page.evaluate('tieScores(tieKey).stats[1]>0')
    page.locator('#tieNext').click()
    page.locator('#tieQuestion').select_option('118')
    assert page.locator('#tieQuestion option').count()==119
    page.locator('#language').click()
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    question=page.locator('#tieStem').inner_text()
    page.locator('#tieInspect').click()
    assert page.locator('#wordStem').inner_text()==question
    key=page.evaluate('tieKey')
    page.locator('#models [data-key=qwen]').click()
    assert page.evaluate('tieKey')==key
    page.locator('#tieLow').click()
    assert page.evaluate('tieScores(tieKey).stats[1]>=-5')
    page.locator('#tieToggle').click()
    assert page.locator('#tieBody').is_hidden() and 'ties=' not in page.url
    print('Verified key endpoints, 476 one-answer changes and shared edits at',width,flush=True)
