"""Check the extracted offline tour and every mask entry against the prompt grid."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile
from playwright.sync_api import sync_playwright

HERE=Path(__file__).resolve().parent


def check(browser, dest, width, exact, paper):
    page=browser.new_page(viewport={'width':width,'height':970})
    errors=[]
    requests=[]
    page.on('request',lambda r:requests.append(r.url))
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_default_timeout(7000)
    url=(dest/'START.html').as_uri()
    page.goto(url)
    def fit():
        assert not errors,errors
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),width
    fit()
    page.screenshot(path=HERE.parent/'build'/f'tour-{width}.png',full_page=True)
    def bounds(language):
        panel = page.locator('#audit')
        assert page.locator('html').get_attribute('lang') == language
        page.locator('#auditTitle').click()
        assert panel.evaluate('e => e.open')
        for name in ('groups', 'crossed'):
            page.locator('#fits').set_checked(name == 'crossed')
            fit()
            assert page.locator('#bounds td.right').count() == 12
            items = page.locator('#bounds td').all_text_contents()
            assert len(items) == 12
            pos = 0
            for m in ('qwen', 'dasheng'):
                policy = exact['models'][m]
                assert policy['decision'][name]
                for metric in ('transfer', 'retention', 'single'):
                    expected = policy['outcomes'][metric][name]['interval'][0]
                    a, b = items[pos:pos+2]
                    assert a.startswith('✓ ') and b.startswith('✓ ')
                    assert abs(float(b[2:].rstrip('%')) - expected) <= .00501
                    assert abs(float(a[2:].rstrip('%')) - paper[m][metric][name][0]) <= .00501
                    assert a.endswith('%') == b.endswith('%') == (metric == 'single')
                    pos += 2
        if width in (1220, 340):
            panel.screenshot(path=HERE.parent/'build'/f'bounds-{language}-{width}.png')
        page.locator('#fits').uncheck()
        page.locator('#auditTitle').click()
        assert not panel.evaluate('e => e.open')
    bounds('zh-Hant')
    page.locator('#w1').click()
    assert page.locator('#pairs .answer').all_text_contents()[:4]==['× 無','✓ 無']*2
    page.locator('#q1').click()
    page.locator('#m1').click()
    page.locator('#s').select_option('5')
    page.locator('#o').select_option('1')
    page.locator('#lang').click()
    page.reload()
    fit()
    assert page.evaluate('JSON.stringify(state)===JSON.stringify({lang:1,m:1,w:1,q:1,s:5,o:1})')
    page.screenshot(path=HERE.parent/'build'/f'tour-en-{width}.png',full_page=True)
    bounds('en')
    for ident in ('poster','article','paper'):
        assert (dest/page.locator('#'+ident).get_attribute('href')).is_file()
    # Check the fully decoded truth, order, write slot and method on each item.
    count=page.evaluate("""() => {
      let count=0;
      for(let m=0;m<2;m++)for(let w=0;w<2;w++)for(let q=0;q<2;q++)
        for(let s=0;s<6;s++)for(let o=0;o<2;o++){
          Object.assign(state,{m,w,q,s,o});render();
          const masks=data.models[models[m]].mask;
          const cells=Array.from(document.querySelectorAll('.answer'));
          if(cells.length!==8)return false;
          for(const [i,cell] of cells.entries()){
            const trial=i>>1,file=i&1;
            const a=masks[[0,1,1,2][trial]];
            const index=[w,w,q+2,q+2][trial]*4+2+q;
            const yes=(a[a.length===6?s:0][file][o]&(1<<index))!==0;
            if(yes!==cell.textContent.endsWith('Yes')||cell.classList.contains('yes')!==(yes===(file===q)))return false;
            count++;
          }
          if(document.documentElement.scrollWidth>innerWidth)return false;
        }
      return count;
    }""")
    assert count==768,(width,count)
    urls=page.evaluate("Array.from(document.querySelectorAll('#detail, #paths a'),a=>a.href)")
    for link,selector in zip(urls,('#group','#mixName','#sameRecord','#tieStem'),strict=True):
        page.goto(link)
        page.wait_for_selector(selector)
        fit()
        if selector=='#group':
            assert page.evaluate("model==='dasheng'&&initial===1&&target===1&&db.seeds[seed]===79&&layout===1")
    assert all(s.startswith('file:') for s in requests)
    print('Verified',count,'answers, 48 lower endpoints and four deep links at',width,flush=True)
    page.close()


def main():
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    (HERE.parent/'build').mkdir(exist_ok=True)
    info=json.loads((HERE/'tour.json').read_text())
    archive=HERE/info['zip']
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==info['sha256']
    with tempfile.TemporaryDirectory(dir=HERE.parent/'build') as td:
        path=Path(td)
        with zipfile.ZipFile(archive) as z:
            assert set(z.namelist())==set(info['files'])
            z.extractall(path)
        for file,expected in info['files'].items():
            assert hashlib.sha256((path/file).read_bytes()).hexdigest()==expected
        exact=json.loads((path/'exact.json').read_text())
        assert exact['explorer_sha256']==info['files']['explorer.html']
        paper={}
        for m,r in exact['models'].items():
            data=HERE.parents[2]/'reuse'/m/'results.json'
            main=json.loads(data.read_bytes())['conditions']['familiar_seq']
            comp=main['contrasts'][r['method']+'-matched']
            paper[m]={'transfer':comp['redirect_pair'],'retention':comp['match_pair'],
                      'single':main['summary'][r['method']]['redirect']}
        with sync_playwright() as p:
            browser=p.chromium.launch(args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'])
            for width in (1220,390,340):
                check(browser,path,width,exact,paper)
            browser.close()


if __name__=='__main__':main()
