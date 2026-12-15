"""Optional browser verification of the private offline listening demo."""
from pathlib import Path
from playwright.sync_api import sync_playwright

S=Path(__file__).resolve().parent
build=S/'build'
url=(build/'listening.html').as_uri()


def check(browser,width):
    p=browser.new_page(viewport=dict(width=width,height=1060),device_scale_factor=1)
    issues=[]
    p.on('pageerror',lambda e:issues.append(str(e)))
    p.on("request",lambda r:issues.append(r.url[:60]) if r.url!=url and not r.url.startswith('data:') else None)
    p.goto(url)
    def on(condition,arg=None):
        # An event listener avoids eval inside the page's strict content policy.
        script="""async i=>new Promise((resolve,reject)=>{
          const events=['timeupdate','seeked','play','loadeddata','canplay'];
          const timeout=setTimeout(()=>reject(Error('Missing audio event')),7000);
          function ready(){
            if(!("""+condition+"""))return;
            clearTimeout(timeout);
            for(const a of players)for(const n of events)a.removeEventListener(n,ready);
            resolve(true);
          }
          for(const a of players)for(const n of events)a.addEventListener(n,ready);
          ready();
        })"""
        assert p.evaluate(script,arg)
    def layout():
        assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),width
        assert p.evaluate("Array.from(document.querySelectorAll('.track,.ledger,.table-wrap')).every(el=>el.scrollWidth<=el.clientWidth+1)")
        assert not issues,issues
    assert p.locator('#result').is_hidden()
    if width==1220:
        hashes=p.evaluate("""async()=>Promise.all(DATA.cases.flatMap(c=>c.evidence.map(async e=>{
          const v=Uint8Array.from(atob(e.audio),x=>x.charCodeAt(0));
          const d=await crypto.subtle.digest('SHA-256',v);
          return [e.wave,Array.from(new Uint8Array(d),x=>x.toString(16).padStart(2,'0')).join('')];
        })))""")
        assert len(hashes)==6 and all(a==b for a,b in hashes)
    for j in range(3):
        p.locator('#tabs button').nth(j).click()
        on("players.every(p=>p.readyState>=2&&p.duration===10.25)")
        layout()
        if not j:p.screenshot(path=build/f'listen-prompt-{width}.png',full_page=True)
        for i in range(2):
            p.locator('#play'+str(i)).click()
            on('players[i].currentTime>0&&!players[i].paused&&players[1-i].paused',arg=i)
            p.locator('#second'+str(i)).click()
            on('players[i].currentTime>=5.25',arg=i)
            p.locator('#play'+str(i)).click()
        p.locator('[data-guess="'+str(j)+'"]').click()
        layout()
        assert p.locator('#outcomes tbody tr').count()==(3 if not j else 4)
        def paired(k):return p.locator('[data-method="'+k+'"] td').nth(3).inner_text()
        if not j:
            assert paired('early')=='×' and paired('frame')=='✓'
            p.screenshot(path=build/f'listen-results-{width}.png',full_page=True)
        else:
            assert paired('diagonal')=='✓' and (paired('adaptive')=='✓')==(j==1)
        p.locator('#initial button').last.click()
        if not j:assert p.locator('[data-method="matched"] td').nth(1).inner_text()=='No'
        p.locator('#lang').click()
        p.locator('#audit > summary').click()
        p.locator('#fit').select_option('5')
        p.locator('#order').select_option('1')
        assert '79' in p.locator('#sample').inner_text()
        layout()
        p.locator('#lang').click()
        layout()
        if j==2:p.screenshot(path=build/f'listen-loss-{width}.png',full_page=True)
        count=p.evaluate("""() => {
           let n=0;
           for(seed=0;seed<6;seed++)for(order=0;order<2;order++)for(first=0;first<2;first++){
             renderScores();
             for(const tr of document.querySelectorAll('[data-method]')){
               const k=tr.dataset.method;
               for(let i=0;i<2;i++){
                 let row=current().evidence[i].records[seed][k];
                 if(row.length===2&&Array.isArray(row[0][0]))row=row[first];
                 const wanted=(row[order][1]>row[order][0]?1:0)===order?'Yes':'No';
                 if(tr.children[i+1].innerText!==wanted)throw Error('Answer mismatch');
                 n++
               }
             }
           }
           seed=first=order=0;
           return n;
        }""")
        assert count==48*(3 if not j else 4)
        p.locator('#hide').click()
        assert p.locator('#result').is_hidden() and not p.locator('#message').inner_text()
    assert not issues,issues
    p.close()
    print(width,'six clips played, all 528 decisions agree with stored logits',flush=True)


if __name__=='__main__':
    with sync_playwright() as kit:
        browser=kit.chromium.launch(args=['--disable-gpu','--no-sandbox','--disable-dev-shm-usage'])
        for width in (1220,390,340):check(browser,width)
        browser.close()
