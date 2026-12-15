"""Optional end-to-end UI test. All browser traffic must remain local."""
import json,sys,re,os
from pathlib import Path
from playwright.sync_api import sync_playwright

S=Path(__file__).resolve().parent
tmp=S/'build'
preview='--dev' in sys.argv
page_file=(tmp if preview else S)/'explorer.html'


def verify(browser,width):
    page=browser.new_page(viewport={'width':width,'height':1024},device_scale_factor=1)
    urls=[]
    errors=[]
    page.on("request",lambda r:urls.append(r.url))
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(page_file.as_uri())
    def in_bounds():
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),width
    in_bounds()
    assert page.locator('#group option').count()==(32 if preview else 80)
    assert page.locator('#work table').count()==3
    assert page.locator('#work tbody tr').count()==14
    assert page.locator('#models button').count()==2
    assert page.locator('.envelope svg').count()==2
    ids=page.locator('.chip code').all_text_contents()
    assert len(ids)==4 and ids[0]==ids[2] and ids[1]!=ids[3]
    assert page.locator('.envelope path').count()==6
    assert page.locator('#summary .meter').count()==(0 if preview else 3)
    page.screenshot(path=tmp/f'desktop-{width}.png',full_page=True)
    page.get_by_text('下一組',exact=False).first.click()
    assert page.locator('#group').input_value()=='1'
    page.locator('#group').select_option(str(31 if preview else 79))
    page.locator('#slot').select_option('1')
    page.locator('#layout').select_option('1')
    page.locator('#target').select_option('1')
    page.locator('#seed').select_option('5')
    page.locator('#opposite').click()
    page.locator('button[data-key="keep1"]').click()
    page.locator('#models button').last.click()
    page.locator('#gridCompare summary').click()
    assert page.locator('#grid').is_visible()
    assert page.evaluate('trial()')==dict(i=3,j=1,files=[1,3])
    page.locator('#language').click()
    assert page.locator('html').get_attribute('lang')=='en'
    assert page.locator('#models [aria-pressed=true]').inner_text()=='MiDashengLM'
    in_bounds()
    # Re-evaluate every displayed verdict using the bit masks and explicit substitutions.
    assert page.evaluate('location.hash.includes("tab=read")')
    selected=page.url
    page.reload()
    assert page.evaluate('trial()')==dict(i=3,j=1,files=[1,3])
    assert page.locator('#models [aria-pressed=true]').inner_text()=='MiDashengLM'
    assert page.locator('#seed').input_value()=='5'
    for button,desired in [('better',True),('worse',False)]:
        pivot=page.locator('#'+button)
        if pivot.is_enabled():
            pivot.click()
            previous=page.locator('#work table:first-of-type tbody tr').first.locator('td').nth(3)
            now=page.locator('#work table:first-of-type tbody tr.rowChosen td').nth(3)
            assert (previous.inner_text()=='Pass')!=desired and (now.inner_text()=='Pass')==desired
    page.goto(selected)
    count=page.evaluate("""()=>{
       let n=0;
       for(let t of ['qwen','dasheng'])for(let g of [0,1,db.groups.length-1])
       for(let f of [0,1])for(let o of [0,1])for(let z of [0,1]){
          model=t;group=g;slot=f;layout=o;initial=z;target=1-z;seed=5;keep=z;reading();
          let [i,j]=[2*f+z,2*(1-f)+1-z],rs=f===0?[2*z,2*z+1]:[z,2+z];
          const lines=document.querySelectorAll('#work table:first-of-type tbody tr');
          for(let k=0;k<4;k++){
             let a=db.models[t].mask[g][[0,1,1,2][k]],idx=(k===2?j:i)*4+j;
             let yes=rs.map(c=>Boolean((a[k===3?0:5][c][o]>>>idx)&1));
             let ok=yes.every((pred,m)=>pred===(m===1-z));
             let cols=lines[k].querySelectorAll('td');
             if((cols[3].innerText.trim()==='Pass')!==ok)throw Error(t+g+'pair');
             for(let l=0;l<2;l++)if(cols[1+l].innerText.endsWith('Yes')!==yes[l])throw Error('reply');
             n++;
          }
       }
       draw();return n;
    }""")
    assert count==192
    page.locator('#fourCompare summary').click()
    page.locator('#fourFiles button').last.click()
    assert page.evaluate('fourShown && fourFile===1')
    assert page.locator('#fourBody tbody tr').count()==6
    page.reload()
    assert page.evaluate('fourShown && fourFile===1')
    assert page.locator('#fourBody').is_visible()
    if not preview:assert page.locator('#fourBody .note').count()==2
    in_bounds()
    page.locator('#fourCompare').screenshot(path=tmp/f'four-{width}.png')
    assert page.evaluate('''()=>{
      for(const k of ['qwen','dasheng'])for(const order of [0,1])for(const fi of [0,1]){
        model=k;layout=order;fourFile=fi;singleWrite();
        const t=trial(),c=t.files[fi],cells=document.querySelectorAll('#fourBody tbody tr');
        for(const [j,m] of ['matched',local().method].entries()){
           for(const o of [0,1]){
             const src=local().mask[group][{matched:0,direct:2,rebind:1}[m]];
             const word=src[m==='direct'?0:seed][c][order^o];
             const result=[0,1,2,3].map(q=>Boolean(word & (1<<(4*(m==='rebind'?q:t.i)+q))));
             if(!o && result.some((a,q)=>a!==cells[q].cells[2+j].innerText.endsWith('Yes')))return false;
             const n=result.filter((a,q)=>a===bits(q,c)).length;
             if(cells[4+o].cells[2+j].innerText!==n+' / 4')return false;
           }
        }
      }
      draw();return true;
    }''')
    page.locator('#views button').nth(1).click()
    has_budget=page.evaluate('Boolean(local().budget)')
    if not preview:assert has_budget
    if has_budget:
        for i in (0,1):
            page.locator('#models button').nth(i).click()
            assert page.locator('.choice button').count()==8
            for j in (0,3,5,7):
                page.locator('.choice button').nth(j).click()
                page.locator('#probe').focus()
                page.keyboard.press('End')
                assert page.locator('#probe').input_value()=='63'
                assert page.locator('#calc .rowChosen').count() in (1,2)
            if not preview:
                assert page.locator('#certify').is_visible()
                if page.locator('#jointToggle').get_attribute('aria-pressed')=='true':
                    page.locator('#jointToggle').click()
                assert page.locator('#jointQuestion tbody .pass').count()==0
                page.locator('#jointToggle').click()
                assert page.locator('#jointQuestion tbody .pass').count()==4
                assert len(page.locator('#jointCount sup').all_inner_texts())==2
                with page.expect_download() as request:
                    page.locator('#jointQuestion a').click()
                download=request.value
                assert download.suggested_filename=='one-bit-check.zip'
                from one_bit_package import build
                assert download.path().read_bytes()==build()
                download.delete()
                page.locator('#jointToggle').click()
                for cohort in (0,1):
                    page.locator('#certSet').select_option(str(cohort))
                    for policy in (0,1,2,3):
                        page.locator('#certMethod').select_option(str(policy))
                        for crossed in (0,1):
                            page.locator('#certDraw').select_option(str(crossed))
                            page.locator('#certNone').click()
                            assert page.locator('#certStatus .tag').count()==1
                            page.locator('#certMax').click()
                            expect='.pass' if i==1 or policy!=3 else ('.fail' if not cohort else '.tag')
                            assert page.locator('#certStatus '+expect).count()==1
                            assert page.evaluate('document.querySelector("#certData .tab").scrollWidth<=document.querySelector("#certData .tab").clientWidth')
                            if not i and policy==3 and cohort and not crossed:
                                assert '33.008%' in page.locator('#certData').inner_text()
                            if not policy:
                                page.locator('#certFirst').click()
                                assert '0 / ' in page.locator('#certData').inner_text()
                                now=int(page.locator('#certSlider').input_value())
                                assert now==((42,30),(44,37))[i][cohort]
                page.locator('#certMethod').select_option('0')
                page.locator('#certFirst').click()
                page.reload()
                assert page.locator('#certStatus .pass').count()==1
                page.locator('#certify').screenshot(path=tmp/f'aggregate-{width}.png')
            assert page.locator('#disclosures').is_visible()
            for section in (['0'] if preview else ['0','1']):
                page.locator('#audit-stage').select_option(section)
                for mode in ('0','1'):
                    for err in ('0','1'):
                        page.locator('#audit-order').select_option(mode)
                        page.locator('#audit-errors').select_option(err)
                        assert page.evaluate('opened===0')
                        end=page.evaluate('local().audit[stage][tolerance?"robust":"exact"][byWidth?"width":"guided"].length-1')
                        if section=='0':assert end>0
                        if end>0:
                            page.locator('#disclose').click()
                            assert page.evaluate('opened===1')
                            assert '/ 48' in page.locator('#last-disclosure').inner_text()
                            if end>1:page.locator('#resolve').click()
                            assert page.evaluate('opened')==end and page.locator('#disclose').is_disabled()
                            assert page.evaluate('location.hash.includes("step="+opened)')
                            page.locator('#reset-audit').click()
                        assert page.evaluate('opened')==0
                        in_bounds()
            page.locator('#audit-stage').select_option('0')
            page.locator('#audit-order').select_option('0')
            page.locator('#audit-errors').select_option('0')
            page.locator('#disclose').click()
            page.reload()
            assert page.evaluate('opened')==1
            if i==1:page.locator('#disclosures').screenshot(path=tmp/f'audit-{width}.png')
            in_bounds()
            if page.locator('#countBreak').count():
                page.locator('#countBreak').click()
                assert page.locator('#wholeSize .pass').count()==1
                page.locator('#countSlider').focus()
                page.keyboard.press('ArrowLeft')
                assert page.locator('#wholeSize .fail').count()==1
                page.reload()
                assert page.locator('#wholeSize .fail').count()==1
                page.locator('#countReset').click()
                assert page.locator('#countSlider').input_value()=='320'
                assert page.locator('#wholeSize .pass').count()==1
                in_bounds()
        page.screenshot(path=tmp/f'budget-{width}.png',full_page=True)
        if page.evaluate('Boolean(local().prefix)'):
            page.locator('#strategy [data-key=prefix]').click()
            for m in (0,1):
                page.locator('#models button').nth(m).click()
                assert page.locator('#fileID option').count()==128
                page.locator('#fileID').select_option('127')
                page.locator('#level').focus()
                page.keyboard.press('Home')
                for j in range(4):
                    if j:page.keyboard.press('ArrowRight')
                    assert page.evaluate('view==="prefix" && byteRow===127 && byteStep==='+str(j))
                    assert page.evaluate('''["whole","planes"].every(k=>{
                      const x=local().prefix.rows[byteRow].steps[byteStep],y=[...document.querySelectorAll("."+k+" .barsBits i")];
                      const full=local().prefix.rows[byteRow].steps[3].planes;
                      return y.length===full.length && y.every((v,i)=>Math.abs(parseFloat(v.style.height)-100*x[k][i]/full[i])<.001);
                    })''')
                    in_bounds()
                assert page.evaluate('''new Set(Array.from(document.querySelectorAll("#reconstruction tbody tr"),r=>r.cells[1].innerText)).size===1''')
                page.keyboard.press('ArrowLeft')
                page.reload()
                assert page.evaluate('byteRow===127 && byteStep===2 && view==="prefix"')
                if not m:page.screenshot(path=tmp/f'prefix-{width}.png',full_page=True)
            if not preview or page.evaluate('Boolean(local().suffix)'):
                page.locator('#strategy [data-key=suffix]').click()
                assert page.locator('#suffixSet option').count()==(1 if preview else 3)
                for m in (0,1):
                    page.locator('#models button').nth(m).click()
                    for cohort in range(1 if preview else 3):
                        page.locator('#suffixSet').select_option(str(cohort))
                        amount=(16*32 if preview else (128*32,64*32,80*8)[cohort])*(1 if m else 6)
                        if not preview:
                            assert page.locator('#extraAccuracy tbody tr').count()==3
                            assert page.evaluate('''()=>{
                                const {data,bins}=fetchCases();
                                const z=data.accuracy.estimates;
                                return Math.abs(100*bins[1].length/bins[0].length-z.fixed[0])<1e-8
                                    && Math.abs(100*bins[2].length/bins[0].length-z.harmed[0])<1e-8
                                    && z.pair_oracle[0]>=z.pair_selective[0]
                                    && Math.abs(z.pair_change_random[0]+z.pair_random[0]-z.pair_selective[0])<1e-8
                            }''')
                        assert page.evaluate('''n=>{
                          const {data,bins,info,human}=fetchCases(),r=data.indicators,span=human?4:16;
                          const eq=(a,b)=>Math.abs(100*a-b[0])<1e-8;
                          let changes=0,extra=0,left=0,expected=0,sn=0;
                          for(const [i,c] of bins[0].entries()){
                            if(c.take!==(Math.abs(c.first)<info.threshold))return false;
                            changes+=Number(c.a!==c.b);
                            extra+=Number(c.take);
                            left+=Number(!c.take&&c.a!==c.b);
                            if(i%span===span-1){
                              const group=bins[0].slice(i+1-span,i+1);
                              expected+=group.filter(y=>y.a!==y.b).length*group.filter(y=>!y.take).length/span;
                              sn++;
                            }
                          }
                          return bins[0].length===n&&sn*span===n&&eq(extra/n,r.fetch)&&eq(changes/n,r.half_drift)
                            &&eq((n-extra)/2/n,r.saved)&&eq(expected/n,r.random)&&eq(left/n,r.drift)
                            &&bins.slice(1).flat().length===n
                        }''',amount)
                        for k in (0,1,2,3,4,5):
                            if page.locator('#suffixFilter option').nth(k).is_disabled():continue
                            page.locator('#suffixFilter').select_option(str(k))
                            assert page.locator('#tailN').input_value()=='1'
                            page.locator('#tailPrev').click()
                            assert page.evaluate('fetchIndex===fetchCases().bins[fetchKind].length-1')
                            page.locator('#tailNext').click()
                            assert page.evaluate('fetchIndex===0')
                            in_bounds()
                        page.reload()
                        assert page.evaluate('view==="suffix" && fetchCohort==='+str(cohort))
                        page.locator('#suffixFilter').select_option('0')
                        page.locator('#tailN').fill('3')
                        page.locator('#tailN').press('Enter')
                        assert page.evaluate('fetchIndex===2')
                        assert page.locator('#cacheOrder option').count()==24
                        if width==1220:
                            assert page.evaluate('''()=>{
                                const {bins,data}=fetchCases();
                                const stats={saved:0,repeat:0,drift:0,affected:0,half:0,full:0,cached:0,fixed:0,extra:0,order:0};
                                const list=bins[0];
                                let count=0;
                                if(new Set(cacheOrders.map(x=>x.join(''))).size!==24)return false;
                                for(let i=0;i<list.length;i+=4){
                                  const items=list.slice(i,i+4);
                                  if(items.some((x,j)=>x.q!==j||x.v!==items[0].v||x.s!==items[0].s||
                                     x.g!==items[0].g||x.o!==items[0].o))return false;
                                  for(const order of cacheOrders){
                                    const t=replayCache(items,order), u=replayCache(items,order,true);
                                    if(t.saved!==u.saved||u.turns.some(x=>x.value!==(
                                        items[x.n].take?items[x.n].b:items[x.n].a)))return false;
                                    stats.fixed+=Number(u.all);
                                    stats.extra+=(u.calls-t.calls)/4;
                                    stats.order+=Number(items.some(x=>x.take)&&items.some(x=>x.kind===5));
                                    if(t.turns.reduce((s,x)=>s+x.blocks,0)!==2*(1-t.saved))return false;
                                    if(t.calls!==4+Number(items.some(x=>x.take)))return false;
                                    if(t.turns.some(x=>x.changed&&items[x.n].kind!==5))return false;
                                    stats.saved+=t.saved;stats.repeat+=t.calls-4;stats.drift+=t.drift;
                                    stats.affected+=Number(t.drift>0);stats.cached+=Number(t.all);
                                    stats.half+=Number(items.every(x=>x.a===x.truth));
                                    stats.full+=Number(items.every(x=>x.b===x.truth));
                                    count++;
                                  }
                                }
                                return db.pilot||Object.keys(stats).every(k=>
                                 Math.abs(stats[k]*100/count-data.session[k][0])<1e-8);
                            }''')
                        page.locator('#cacheDemo summary').click()
                        page.wait_for_function('cacheOpen')
                        page.locator('#cacheOrder').select_option('23')
                        page.locator('#cacheMode').select_option('1')
                        page.reload()
                        assert page.evaluate("cacheOpen&&cacheFixed===1&&cacheOrder===23&&fetchIndex===2")
                        assert page.locator('#cacheDemo .mixedLine').count()==4
                        in_bounds()
                        if m==0 and not cohort:page.locator('#cacheDemo').screenshot(path=tmp/f'cache-{width}.png')
                        page.locator('#cacheMode').select_option('0')
                        if not (preview or cohort or m):
                            assert page.evaluate('''()=>{
                                const {bins,sources}=fetchCases(), z=bins[0].slice(3220,3224);
                                return sources[z[0].g].key==='repeat-016'&&
                                  replayCache(z,cacheOrders[0]).all&&!replayCache(z,cacheOrders[9]).all&&
                                  cacheOrders.every(o=>!replayCache(z,o,true).all);
                            }''')
                        page.locator('#cacheDemo summary').click()
                        page.wait_for_function('!cacheOpen')
                        assert page.locator('#sameRecord').count()==int(cohort==2)
                        if cohort==2:
                            for code in range(8):
                                test=(code^(code>>1))
                                for j,name in enumerate(('mixedRead','mixedOther','mixedPrompt')):
                                    page.locator('#'+name).select_option(str((test>>j)&1))
                                assert page.evaluate('''()=>{
                                   const {data,bins,info,sources}=fetchCases(),c=bins[fetchKind][fetchIndex];
                                   const result=mixedTrial(sources,data,c,info.threshold);
                                   const flags=document.querySelectorAll('#sameRecord .mixedLine .pass');
                                   return result.binary[0].truth!==result.binary[1].truth&&
                                     (flags.length===3)===result.correct &&
                                     result.file.length===16&&
                                     result.word.reference.length===3
                                }''')
                                in_bounds()
                            page.reload()
                            assert page.evaluate("mixedPrompt===1&&mixedRead===0&&mixedOther===0&&fetchIndex===2")
                            if m==0:page.locator('#sameRecord').screenshot(path=tmp/f'mixed-{width}.png')
                        if not m and not cohort:page.screenshot(path=tmp/f'suffix-{width}.png',full_page=True)
                if '--audio' in sys.argv:
                    page.locator('#tailPlay').click()
                    page.wait_for_function('document.getElementById("audio").readyState >= 2',timeout=8000)
                    seconds=10.25 if preview else page.evaluate('''()=>{
                         const {bins,sources}=fetchCases();
                         return sources[bins[fetchKind][fetchIndex].g].sec;
                    }''')
                    assert abs(page.locator('#audio').evaluate('a=>a.duration')-seconds)<.01
            page.locator('#strategy [data-key=budget]').click()
            assert page.locator('#library').is_visible()
        elif not preview:raise AssertionError('No prefix demonstration')
    if not preview or '--fixture' in sys.argv:
        page.locator('#views button').nth(2).click()
        for i in (0,1):
            page.locator('#models button').nth(i).click()
            for j in (0,1):
                page.locator('#speed-head button').nth(j).click()
                assert page.locator('#work table').count()==4
                assert page.locator('#eighth-results tr.rowChosen').count()==1
                assert page.locator('#eighth-results tbody tr').count()==4
                assert page.locator('#work table').first.locator('tbody tr').count()==4
                assert page.locator('#work table').last.locator('tbody tr').count()>=3
                horizon=page.locator('#horizon')
                horizon.focus()
                page.keyboard.press('Home')
                def times():
                    return [float(t) for t in page.locator('#time-rows strong').all_inner_texts()]
                low=times()
                page.keyboard.press('End')
                assert horizon.input_value()=='8'
                assert all(a<b for a,b in zip(low,times(),strict=True))
                in_bounds()
        page.reload()
        assert page.locator('#horizon').input_value()=='8'
        page.screenshot(path=tmp/f'cost-{width}.png',full_page=True)
    if not preview or '--fixture' in sys.argv:
        page.locator('#views [data-key="human"]').click()
        assert page.locator('#clip option').count()==198
        assert page.locator('.responses tr').count()==7
        page.locator('#clip').select_option('197')
        page.locator('#humaninitial').select_option('3')
        page.locator('#whichpair').select_option('1')
        page.locator('#seed').select_option('3')
        page.locator('#layout').select_option('1')
        for j in (0,1):
            page.locator('#models button').nth(j).click()
            assert page.evaluate('requestsFor(example).i')==3
            assert page.evaluate('requestsFor(example).j!==requestsFor(example).l')
            y=page.evaluate('requestsFor(example).reply("direct",1)[0]')
            assert page.locator('table.responses tbody tr').nth(1).locator('td').last.text_content().endswith(y if y.strip() else '(empty)')
            page.locator('#pairjump').click()
            assert page.locator('#clip').input_value()!='197'
            page.locator('#pairjump').click()
            assert page.locator('#clip').input_value()=='197'
            assert page.locator('#work table').first.locator('tbody tr').count()==5
            assert page.evaluate('location.hash.includes("tab=human")')
            page.reload()
            assert page.locator('#clip').input_value()=='197' and page.locator('#humaninitial').input_value()=='3'
            assert page.locator('#whichpair').input_value()=='1' and page.locator('#seed').input_value()=='3'
            if not preview or page.evaluate("Boolean(local().human.additional)"):
                assert page.locator('.natTrial tbody tr').count()==5
                assert page.locator('.natRates tbody tr').count()==4
                for button,field in [('natFixed','restored'),('natLost','displaced')]:
                    selector=page.locator('#'+button)
                    if selector.is_enabled():
                        selector.click()
                        assert page.evaluate('recordDecision(example).'+field)
                        for method,expected in [(0,True),(1,field=='displaced'),(3,field=='restored')]:
                            row=page.locator('.natTrial tbody tr').nth(method)
                            assert row.locator('td').nth(3).locator('.pass' if expected else '.fail').count()==1
                if width==1220:
                    counts=page.evaluate('''()=>{
                      let trials=0,opportunities=0,restored=0,displaced=0;
                      const [s,o,w,p]=[seed,layout,firstQuestion,pairIndex];
                      for(seed=0;seed<6;seed++)for(layout=0;layout<2;layout++)
                        for(firstQuestion=0;firstQuestion<4;firstQuestion++)for(pairIndex=0;pairIndex<2;pairIndex++)
                          for(let n=0;n<db.human.length;n++){
                            const v=recordDecision(n);
                            trials++;
                            if(v.win("matched")&&!v.win("frame"))opportunities++;
                            if(v.restored)restored++;
                            if(v.displaced)displaced++;
                          }
                      [seed,layout,firstQuestion,pairIndex]=[s,o,w,p];
                      return {trials,opportunities,restored,displaced}
                    }''')
                    assert counts==page.evaluate('local().human.additional.counts')
            for name,win in [('realplus',True),('realminus',False)]:
                btn=page.locator('#'+name)
                if btn.is_enabled():
                    btn.click()
                    assert page.evaluate('requestsFor(example).bothCorrect(local().method)')==win
                    assert page.evaluate('requestsFor(example).bothCorrect("matched")')!=win
            in_bounds()
            page.locator('#clip').select_option('197')
        page.locator('#language').click()
        in_bounds()
        page.screenshot(path=tmp/f'human-{width}.png',full_page=True)
        if '--audio' in sys.argv:
            for name in ['here-audio','swap-audio']:
                page.locator('#'+name).click()
                page.wait_for_function('document.getElementById("audio").readyState >= 2',timeout=8000)
                expected=page.evaluate('db.human['+('example' if name=='here-audio' else 'db.human[example].other')+'].sec')
                assert abs(page.locator('#audio').evaluate('a=>a.duration')-expected)<.02
    extra=page.evaluate("Boolean(db.ranking)")
    if extra:
        page.locator('#views [data-key="rank"]').click()
        assert page.locator('#rkPair option').count()==512
        assert page.locator('#cutTable').is_visible()
        in_bounds()
        assert page.evaluate("""() => {
          for(const d of db.ranking){
            const rules=['native','global','specific',...(d.bank?['bank']:[])];
            for(const k of rules){
              let total=0;
              for(const [i,c] of d.config.entries()){
                layout=i%2;
                const n=range(d.rows.length).filter(index=>thresholdHit(d,c,index,k).pair).length;
                if(k==='global'&&n!==c.count)return false;
                if(k==='bank'){
                  for(const [trial,values] of c.scores.entries()){
                    const item=c.entries[d.rows[trial][1]],ref=item.references;
                    if(ref.length!==31||ref.slice().sort((a,b)=>a-b)[23]!==item.bank)return false;
                    for(const x of values){
                      const result=scanPrefix(x,ref,31);
                      if(result.answer!==(x>item.bank?'yes':'no')||result.stop<8||result.stop>31)return false;
                      if(scanPrefix(x,ref,result.stop-1).answer!=='unknown')return false;
                      if(scanPrefix(x,ref,result.stop).answer!==result.answer)return false;
                    }
                  }
                }
                total+=n;
              }
              if(Math.abs(100*total/(d.rows.length*d.config.length)-d.rates[k])>1e-9)return false;
            }
          }
          layout=0;seed=0;draw();return true;
        }""")
        if page.locator('#rkChange').is_enabled():page.locator('#rkChange').click()
        if page.locator('html').get_attribute('lang')!='zh-Hant':page.locator('#language').click()
        page.screenshot(path=tmp/f'threshold-{width}.png',full_page=True)
        page.locator('#rkSeed').select_option('5')
        page.locator('#rkOrder').select_option('1')
        page.locator('#rkPair').select_option('511')
        page.locator('#cutButtons [data-key="specific"]').click()
        assert page.locator('#cutTable tr.rowChosen').count()==1
        for key in ['End','Home','ArrowRight']:
            page.locator('#cutoffRange').focus()
            page.keyboard.press(key)
            assert page.evaluate("cutoffRule==='manual'")
        previous=page.locator('#cutValue').text_content()
        page.reload()
        assert page.locator('#cutValue').text_content()==previous
        assert page.locator('#rkPair').input_value()=='511'
        assert page.locator('#rkSeed').input_value()=='5'
        assert page.locator('#rkOrder').input_value()=='1'
        in_bounds()
        for ix in range(page.locator('#rkData option').count()):
            page.locator('#rkData').select_option(str(ix))
            assert page.locator('#rkPair option').count()==[512,1024,512][ix]
            if page.locator('#cutButtons [data-key="bank"]').count():
                page.locator('#cutButtons [data-key="bank"]').click()
                for code in ('0','1'):
                    page.locator(f'#scanFile [data-key="{code}"]').click()
                    page.locator('#scanReset').click()
                    assert page.locator('#scanState').get_attribute('data-value')=='unknown'
                    page.locator('#scanStep').click()
                    assert page.locator('#scanCount').input_value()=='1'
                    page.locator('#scanStop').click()
                    state=page.locator('#scanState').get_attribute('data-value')
                    assert state in ('yes','no')
                    assert page.locator('#scanRow .decide').count()==1
                    page.locator('#scanCount').focus()
                    page.keyboard.press('ArrowLeft')
                    assert page.locator('#scanState').get_attribute('data-value')=='unknown'
                    page.locator('#scanFull').click()
                    assert state==page.locator('#scanState').get_attribute('data-value')
                    in_bounds()
                page.locator('#scanStop').click()
                page.locator('#scan').screenshot(path=tmp/f'scan-{width}.png')
                for id in ['rkChange','rkMiss']:
                    btn=page.locator('#'+id)
                    if btn.is_enabled():
                        btn.click()
                        assert page.evaluate("cutoffRule==='bank'")
                        assert page.evaluate(f"""() => {{
                           const d=db.ranking[rankSet],c=d.config[2*seed+layout];
                           return thresholdHit(d,c,rankIndex,'bank').pair==={str(id=='rkChange').lower()}&&
                             thresholdHit(d,c,rankIndex,'native').pair!=={str(id=='rkChange').lower()};
                        }}""")
            in_bounds()
        page.locator('#language').click()
        in_bounds()
    if page.evaluate('Boolean(db.recovery)'):
        page.locator('#views [data-key="recover"]').click()
        in_bounds()
        assert page.locator('#recPool option').count()==(1 if preview else 2)
        evaluations=page.evaluate("""() => {
          let checked=0;
          for(const [key,pool] of Object.entries(db.recovery.pools)){
            for(const [model,d] of Object.entries(pool.models)){
              if(d.n!==pool.sources.length*96)throw Error('Trial count');
              for(const [k,s] of Object.entries(d.methods)){
                const byName={};
                const counts=Object.fromEntries(Object.keys(s.counts).map(a=>[a,0]));
                const rates=Object.fromEntries(db.recovery.names.map(a=>[a,0]));
                for(let t=0;t<d.n;t++){
                  const v=recAt(d,t,k);
                  const q=pool.sources[v.g].q[v.j];
                  const by=byName[q]??={n:0,old:0,prior:0,hits:0,single:0};
                  by.n++; by.old+=2*v.read('matched').ok;by.hits+=2*v.read(k).ok;
                  by.single+=Number(v.read(k).a)+Number(!v.read(k).b);
                  for(const [a,b] of recPrior(d,t))by.prior+=Number(a&&!b);
                  for(let i of Object.keys(counts))counts[i]+=Number(v.flags[i]);
                  for(let i of Object.keys(rates))rates[i]+=Number(v.read(i).ok);
                  if(!(bits(v.j,v.p)&&!bits(v.j,v.n)))throw Error('Truth assignment');
                  if(v.flags.restored&&v.flags.displaced)throw Error('Overlapping changes');
                  checked++;
                }
                for(let i of Object.keys(counts))if(counts[i]!==s.counts[i])throw Error(model+k+i);
                for(let i of Object.keys(rates))if(Math.abs(rates[i]*100/d.n-d.rates[i][0])>1e-9)throw Error(i);
                if(!db.pilot){
                  for(const [name,r] of Object.entries(byName)){
                    const ref=d.names.counts[name];
                    if(r.n!==ref.n*24||r.old!==ref.old||r.prior!==ref.prior||
                       r.hits!==ref[k]||r.single!==ref[k+'_single'])throw Error(model+k+name);
                  }
                  for(let i=0;i<3;i++){
                    const v=d.names.methods[k].tests[mixKeys[i]];
                    const f=p=>shiftedNames(d,k,i,p).value;
                    if(Math.abs(f(0)-v.original)>1e-8||Math.abs(f(100)-v.minimum)>1e-8)throw Error('Weights');
                    if(v.radius!=null&&v.radius!=='0'){
                      const [a,b=1]=v.radius.split('/').map(Number);
                      if(Math.abs(f(100*a/b)-[-5,0,50][i])>1e-8)throw Error('Boundary');
                    }
                  }
                  if(((s.new[1]>0)&&(s.original[1]>=-5)&&(s.single[1]>50))!==s.passed)throw Error('Test mismatch');
                  for(const row of d.records)for(const f of row.files){
                    const sum=w=>w.reduce((x,y)=>x+y,0);
                    if(f.left.length!==f.right.length||48+24*f.left.length+sum(f.left)*f.frames+
                       sum(f.right)*f.axes+f.extra!==db.models[model].bytes*8)throw Error('Bit count');
                  }
                }
              }
            }
          }
          return checked;
        }""")
        assert evaluations==(16 if preview else 192)*96*2*3
        page.locator('#models button').first.click()
        page.locator('#recFilter').select_option('7')
        assert page.locator('#recDetail > .tab tbody tr').count()==5
        page.locator('#recPrev').click()
        assert int(page.locator('#recNo').input_value())==(16 if preview else 128)*96
        page.locator('#recNext').click()
        assert page.locator('#recNo').input_value()=='1'
        for i in (0,1,2):
            page.locator('#recMethod').select_option(str(i))
            assert page.locator('#recDetail tbody tr.rowChosen').count()==1
        if not preview:
            page.locator('#recPool').select_option('1')
            page.locator('#recFile > summary').click()
            assert page.locator('#recFile .rec-bits').count()==2
            page.locator('#recFile').screenshot(path=tmp/f'file-{width}.png')
            in_bounds()
        page.locator('#recMethod').select_option('0')
        page.locator('#recNext').click()
        question=page.locator('#recQuestion').inner_text()
        page.reload()
        assert page.locator('#recQuestion').inner_text()==question
        assert page.locator('#recNo').input_value()=='2'
        assert page.locator('#recFilter').input_value()=='7'
        for btn in page.locator('button[data-mode]').all():
            if btn.is_enabled():
                index=btn.get_attribute('data-mode')
                btn.click()
                assert page.locator('#recFilter').input_value()==index
                assert page.locator('#recDetail > .tab tbody tr').count()==5
        page.locator('#recFilter').select_option('0')
        page.locator('#work').screenshot(path=tmp/f'recovery-{width}.png')
        page.locator('#language').click()
        in_bounds()
        page.locator('#models button').last.click()
        page.locator('#recFilter').select_option('7')
        if '--audio' in sys.argv:
            for i in [0,1]:
                page.locator('[data-mixture]').nth(i).click()
                page.wait_for_function('document.getElementById("audio").readyState >= 2',timeout=8000)
                assert abs(page.locator('#audio').evaluate('a=>a.duration')-10.25)<.01
        page.locator('#priorPair > summary').click()
        assert page.locator('#priorPair tbody tr').count()==2
        in_bounds()
        if not preview:
            page.locator('#recPool').select_option('0')
            page.locator('#mixPanel > summary').click()
            assert 'organ playing' in page.locator('#mixName option').first.inner_text()
            page.locator('#mixRange').fill('60')
            assert page.locator('#mixBudget').inner_text()=='60%'
            in_bounds()
            page.locator('#mixPanel').screenshot(path=tmp/f'mix-{width}.png')
            page.locator('#mixJump').click()
            assert 'organ playing' in page.locator('#recQuestion').inner_text()
            assert page.evaluate('recAt(db.recovery.pools.repeat.models.dasheng,recTrial,"adaptive").read("matched").ok')
            page.locator('#models button').first.click()
            page.locator('#recPool').select_option('1')
            page.locator('#mixAxis').select_option('1')
            assert 'a slam?' in page.locator('#mixName option').first.inner_text()
            page.locator('#mixRange').fill('70')
            page.reload()
            assert page.locator('#mixAxis').input_value()=='1' and page.locator('#mixPanel').evaluate('x=>x.open')
            assert page.locator('#mixRange').input_value()=='70'
            page.locator('#mixJump').click()
            assert 'a slam?' in page.locator('#recQuestion').inner_text()
            page.locator('#mixAxis').select_option('2')
            page.locator('#mixName').select_option('12')
            in_bounds()
        print('Verified',evaluations,'recovery comparisons at',width)
    if not preview:
        from test_answers import check_words, check_reference_choices
        assert page.evaluate('Boolean(db.words)')
        check_words(page,width)
        check_reference_choices(page,width)
    page.locator('#views button').first.click()
    if '--audio' in sys.argv:
        page.locator('[data-play]').first.click()
        page.wait_for_function('document.getElementById("audio").readyState >= 2',timeout=8000)
        assert abs(page.locator('#audio').evaluate('a=>a.duration')-10.25)<.01
    assert not errors,errors
    assert all(p.startswith('file:') for p in urls),urls
    print('Verified browser width',width,'local requests',len(urls),'trial verdicts',count,'budgets',has_budget)
    page.close()


with sync_playwright() as p:
    browser=p.chromium.launch(args=['--disable-gpu','--no-sandbox','--disable-dev-shm-usage'])
    for width in (1220,390,340):verify(browser,width)
    browser.close()
