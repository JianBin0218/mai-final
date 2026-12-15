<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>When to Bind a Question to Audio Memory</title>
<style>
:root{--ink:#102e42;--sub:#496275;--teal:#006c60;--foam:#def3ea;--rust:#a53b15;--sand:#ffeadc;--paper:#f6f7f3;--rule:#cfdbd9;--mono:ui-monospace,Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.48 Inter,"Avenir Next","Noto Sans TC",system-ui,sans-serif}
main,header,footer{width:min(1130px,94%);margin:auto}header,footer,.flex,.links,.head,.pick,.pair,.topline{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{padding:20px 0 16px;border-bottom:1px solid var(--rule)}header strong{font-size:.98rem}header strong:before{content:'';display:inline-block;width:26px;height:5px;background:var(--teal);margin:0 12px 3px 0}
h1,h2,h3,p{margin:0}h1{font-size:clamp(1.9rem,3.6vw,3.2rem);letter-spacing:-.025em;line-height:1.2}h2{font-size:1.3rem;line-height:1.35}h3{font-size:1rem}
p{margin-top:9px}a{font-weight:660;color:var(--teal);text-underline-offset:.24em}button,select{cursor:pointer;border:1px solid #b5c6c8;border-radius:7px;color:var(--ink);background:#fff;font:inherit;font-weight:650;font-size:.9rem;min-height:40px;padding:7px 13px}
button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:white}button:hover:not([aria-pressed=true]),select:hover{background:var(--foam)}
:focus-visible{outline:3px solid #d58b2d;outline-offset:3px}.links{gap:16px;font-size:.9rem}.intro{padding:32px 0 22px;max-width:950px}.intro p{color:var(--sub);font-size:1.07rem}
.panel{border-radius:16px;background:white;border:1px solid var(--rule);overflow:hidden}.head{padding:14px 22px;background:var(--ink);color:white}
.head .flex{gap:8px}.head button{font-size:.81rem;padding:6px 10px;border-color:#87a6b4;color:white;background:transparent}
.head button[aria-pressed=true]{background:#def3ea;color:#06483e;border-color:#def3ea}.head button:hover:not([aria-pressed=true]){color:#eafaf8;background:#234c5c}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:24px;align-items:start}.study{padding:20px 23px}.study section{min-width:0}
.scene{border-radius:11px;background:#f0f5f4;margin-top:12px;padding:15px 16px}.ribbon{display:grid;grid-template-columns:1fr 1fr;text-align:center;font-size:.9rem;font-weight:700}
svg{display:block;width:100%;height:65px}.cut{border-top:1px dashed #b5c7c6;margin:9px 0}.small,small{font-size:.84rem;color:var(--sub)}
.name{display:flex;justify-content:space-between;color:var(--sub);font-size:.77rem;font-weight:610}.name code{font-weight:400}
.eyebrow{font-size:.75rem;font-weight:760;color:var(--teal);letter-spacing:.04em;line-height:1.4;display:block;margin:0 0 5px 0}
.pick{gap:6px;justify-content:flex-start}.pick button{flex:1 1 80px}.controls{display:grid;grid-template-columns:1fr 1fr;gap:14px}.controls .pick{margin-top:6px}
table{width:100%;border-collapse:collapse;font-size:.88rem;margin:11px 0 8px}th,td{padding:9px 5px;border-bottom:1px solid var(--rule);text-align:center}th{color:var(--sub);font-size:.81rem}
td:first-child,th:first-child{text-align:left}td:first-child{font-weight:680}.answer{display:inline-block;border-radius:6px;padding:4px 9px;font-size:.83rem;white-space:nowrap;font-weight:740}.yes{color:var(--teal);background:var(--foam)}.no{color:var(--rust);background:var(--sand)}
.tip{border-left:3px solid var(--teal);padding:0 0 0 11px;font-size:.94rem;margin-top:12px}.tip b{color:var(--teal)}
.settings{border-top:1px solid var(--rule);padding:12px 22px;background:#fbfcfa}.settings select{font-size:.84rem;min-height:36px;padding:4px 6px;margin-left:5px}.settings label{font-size:.81rem;color:var(--sub)}
.results{margin:27px 0 15px}.results h2{font-size:1.48rem}.result{padding:18px 22px}.change{font-size:1.93rem;font-weight:745;line-height:1.2;margin:12px 0 8px;font-variant-numeric:tabular-nums}.change b{color:var(--teal)}.change span{font-weight:430;color:var(--sub)}
.cost{font-size:.92rem;margin:12px 0 24px}.path{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:14px 0}
.path a{display:block;text-decoration:none;padding:18px;color:var(--ink);font-weight:500}.path a:hover{border-color:var(--teal);background:#edf8f3}.path b{font-size:1.04rem;color:var(--teal);display:block;margin-bottom:6px}
footer{border-top:1px solid var(--rule);margin-top:23px;padding:20px 0 34px;font-size:.82rem;color:var(--sub)}.right{color:var(--teal)}.other{color:var(--rust)}
.audit{padding:14px 18px;margin:0 0 24px}.audit summary{font-weight:690;color:var(--teal);cursor:pointer}.audit label{display:flex;align-items:center;font-weight:650;font-size:.9rem;gap:7px;margin:13px 0 5px;cursor:pointer}.audit input{accent-color:var(--teal);height:19px;width:19px;margin:0}.audit caption{text-align:left;color:var(--ink);font-weight:720;padding:3px 0;background:transparent}.audit td{white-space:nowrap;font-variant-numeric:tabular-nums}.audit th span{white-space:nowrap}.audit th[scope=row]{font-weight:500}.audit p{max-width:920px}
@media(max-width:880px){.grid.play,.path{grid-template-columns:minmax(0,1fr);gap:14px}.grid{gap:12px}.head,.study,.settings,.result{padding:16px}.scene{padding:12px}.change{font-size:1.64rem}.intro{padding:24px 0 18px}svg{height:58px}}
@media(max-width:615px){.audit{padding:12px}.audit table{margin-bottom:1px}.audit th span{display:block}.audit .grid{gap:7px}main,header,footer{width:92%}.grid{grid-template-columns:minmax(0,1fr)}.intro p{font-size:1rem}.links{gap:10px}.head,.study,.settings,.result{padding:12px}.head .flex{gap:5px}.head button{font-size:.78rem}.pick{gap:4px}.pick button{padding:5px 7px;font-size:.82rem;flex:1 1 auto}.controls{gap:10px}.settings .flex{gap:7px}.controls h3{font-size:.9rem}.scene{padding:9px}.ribbon{font-size:.8rem}svg{height:46px}.links a{font-size:.82rem}.answer{padding:4px;font-size:.76rem}td,th{padding:8px 3px;font-size:.78rem}.tip{font-size:.89rem}.small{font-size:.82rem}.results h2{font-size:1.27rem}}
@media(max-width:410px){html[lang="en"] .pick{display:grid;grid-template-columns:1fr}}
@media(prefers-reduced-motion:no-preference){button,a{transition:background .15s,color .15s}}
</style>
</head>
<body>
<header><strong>Multimodal AI Final Project</strong><nav class="links"><a id="article" href="@@HOME@@article.pdf">Article</a><a id="paper" href="@@HOME@@reuse.pdf">Supplement</a><a id="poster" href="@@HOME@@poster.pdf">Poster</a><button id="lang">English</button></nav></header>
<main>
<div class="intro"><h1 id="title">When to Bind a Question to Audio Memory</h1><p id="lead"></p></div>
<div class="panel">
<div class="head"><strong id="try"></strong><div class="flex" id="models"></div></div>
<div class="grid play study">
<section><span class="eyebrow" id="waveLabel"></span><h2 id="waveTitle"></h2><div id="clips" class="scene"></div><p class="small" id="description"></p></section>
<section><div class="controls" id="questions"></div><div id="pairs" aria-live="polite"></div></section>
</div>
<div class="settings flex"><div class="flex" id="settings"></div><a id="detail" href="@@HOME@@explorer.html">Inspect trials →</a></div>
</div>
<div class="results"><h2 id="aggregate"></h2><p class="small" id="caption"></p></div>
<div id="aggregateCards" class="grid"></div>
<p id="limit" class="cost"></p>
<details class="panel audit" id="audit">
<summary id="auditTitle"></summary>
<p class="small" id="auditDescription"></p>
<label><input type="checkbox" id="fits"><span id="fitText"></span></label>
<div class="grid" id="bounds" aria-live="polite"></div>
<p class="small" id="auditNote"></p>
</details>
<h2 id="tryMore"></h2><div class="path" id="paths"></div>
<noscript>Enable JavaScript for the local demonstration, or use the PDF links above.</noscript>
</main>
<footer><span>When to Bind a Question to Audio Memory</span><span id="source"></span></footer>
<script type="application/json" id="db">@@DATA@@</script>
<script>
'use strict';
const base='@@HOME@@', $=id=>document.getElementById(id), data=JSON.parse($('db').textContent);
const initial=new URLSearchParams(location.hash.slice(1));
const get=(key,len)=>{const n=Number(initial.get(key));return Number.isInteger(n)&&n>=0&&n<len?n:0};
const state={lang:initial.get('lang')==='en'?1:0,m:get('m',2),w:get('w',2),q:get('q',2),s:get('s',6),o:get('o',2)};
const tx=(z,e)=>state.lang?e:z;
const link=(h)=>base+'explorer.html#'+h+'&lang='+tx('zh','en');
const text=(id,t)=>$(id).textContent=t,put=(id,t)=>$(id).innerHTML=t;
const fmt=v=>v.toFixed(2), signed=x=>(x>0?'+':'')+fmt(x), interval=v=>signed(v[0])+' ['+fmt(v[1])+', '+fmt(v[2])+']';
const models=Object.keys(data.models);
function bars(row){
 const color=row?'#ad461c':'#007969';
 const lines=data.bars[row].map((n,i)=>n?'<path stroke="'+(i<100?'#1a3e54':color)+'" d="M '+(i*3+2)+','+(55-n*.52)+'v'+n*1.04+'"/>':'').join('');
 return '<div class="name"><span>'+tx('錄音 ','File ')+(row+1)+'</span><code>'+data.hashes[row]+'</code></div>'+
 '<svg viewBox="0 0 616 110" preserveAspectRatio="none" aria-hidden="true" stroke-width="2.2">'+lines+'</svg>'+
 '<div class="ribbon"><span>'+tx('笑聲','Laughter')+'</span><span class="'+(row?'other':'right')+'">'+
 (row?tx('引擎','Engine'):tx('打字','Typing'))+'</span></div>';
}
function options(k,v){
 return v.map((name,i)=>'<button id="'+k+i+'" data-k="'+k+'" data-v="'+i+'" aria-pressed="'+(state[k]===i)+'">'+name+'</button>').join('');
}
function chooser(k,label,v){
 return '<label>'+label+'<select data-k="'+k+'" id="'+k+'">'+v.map((name,i)=>'<option value="'+i+'" '+(state[k]===i?'selected':'')+'>'+name+'</option>').join('')+'</select></label>';
}
function reply(d,a,file){
 const mask=d.mask[a>1?a-1:a], fit=mask.length===1?0:state.s;
 const prior=a>=2?state.q+2:state.w;
 return Boolean(mask[fit][file][state.o]>>(4*prior+state.q+2)&1);
}
function auditPanel(){
 const both=$('fits').checked,mode=both?'crossed':'groups';
 text('auditTitle',tx('把所有重抽結果都算進去，結論會變嗎？','Does Monte Carlo error change the decision?'));
 text('auditDescription',tx('比較論文中兩萬次重抽和完整分布的 95% 區間下限。每次有放回地抽 80 組聲源，保留組內所有錄音與問題。勾選後，再從六份寫入器中有放回地抽六次。所有聲源組共用這份名單。','Compare the lower endpoints of the 95% intervals from 20,000 draws and the complete bootstrap distribution. Each draw keeps recordings and questions together within 80 resampled groups. Optionally resample the six writer fits once across all groups.'));
 text('fitText',tx('同時重抽寫入器','Also resample writer fits'));
 const criteria=[
  ['transfer',tx('換題增益','New pair gain'),'&gt; 0',0,false],
  ['retention',tx('原題變化','Original change'),'≥ −5',-5,true],
  ['single',tx('換題單題率','Single accuracy'),'&gt; 50%',50,false]
 ];
 put('bounds',models.map(m=>{
   const a=data.models[m].audit;
   const rows=criteria.map(([k,title,goal,cut,closed])=>{
     const pass=x=>closed?x>=cut:x>cut;
     const cells=a[k][mode].map(v=>'<td class="'+(pass(v)?'right':'other')+'">'+(pass(v)?'✓ ':'× ')+(k==='single'?fmt(v)+'%':signed(v))+'</td>').join('');
     return '<tr><th scope="row">'+title+' <span>'+goal+'</span></th>'+cells+'</tr>';
   }).join('');
   return '<table><caption>'+data.models[m].name+'</caption><thead><tr><th scope="col">'+tx('門檻','Criterion')+'</th><th scope="col">'+tx('兩萬次','20,000')+'</th><th scope="col">'+tx('完整分布','Exact')+'</th></tr></thead><tbody>'+rows+'</tbody></table>';
 }).join(''));
 text('auditNote',tx('兩種算法在兩個模型上都通過三項門檻。前兩列是百分點。這項事後核算排除了模擬抽樣的隨機誤差，對新錄音仍有不確定性。','Both calculations pass all three criteria for both readers. The first two rows use percentage points. This retrospective check removes simulation noise. Uncertainty about new recordings remains.'));
}
$('fits').addEventListener('change',auditPanel);
function render(){
 auditPanel();
 const key=models[state.m], d=data.models[key];
 document.documentElement.lang=tx('zh-Hant','en');
 text('lang',tx('English','中文'));text('paper',tx('含附錄','Full paper'));text('article',tx('英文主文','Article'));text('poster',tx('海報','Poster'));
 text('title',tx('換個問題，記憶還有用嗎？','Can the same memory answer a new question?'));
 text('lead',tx('先問有沒有笑聲，再問有沒有打字聲。若第一題改問火車，錄音不變，第二題的回答會跟著變嗎？',
 'First ask about laughter, then ask about typing. Change the first question to trains. Should the answer about typing change?'));
 text('try',tx('改變一個問題，看看四種讀法','Change one question and compare four reads'));
 put('models',options('m',models.map(m=>data.models[m].name)));
 text('waveLabel','FSD50K   /   01     ·     10.25 s');
 text('waveTitle',tx('前半段相同，只換掉後半段','Same beginning, one sound replaced'));
 put('clips',bars(0)+'<div class="cut"></div>'+bars(1));
 text('description',tx('圖為實驗錄音每 50 毫秒的能量輪廓。每段各自作答，兩段都對才算通過。這組示例是在實驗後挑選。','Measured levels every 50 ms. We score the files in separate calls. Both answers must be correct. This example was chosen after evaluation.'));
 const pick=(k,title,vs)=>'<div><h3>'+title+'</h3><div class="pick">'+options(k,vs)+'</div></div>';
 put('questions',pick('w',tx('第一次問','First question'),[tx('笑聲','Laughter'),tx('火車','Train')])+pick('q',tx('現在問','Current question'),[tx('打字','Typing'),tx('引擎','Engine')]));
 const names=['Matched','Early 4-bit','Rebind','Direct'];
 const current=state.q;
 const tag=(r,ok)=>'<span class="answer '+(ok?'yes':'no')+'">'+(ok?'✓ ':'× ')+(r?tx('有','Yes'):tx('無','No'))+'</span>';
 const rows=names.map((title,a)=>{
   const result=[reply(d,a,0),reply(d,a,1)];
   const values=result.map((x,j)=>'<td>'+tag(x,x===(j===current))+'</td>').join('');
   return '<tr><td>'+title+'</td>'+values+'<td class="'+(result[current]&&!result[1-current]?'right':'other')+'">'+
    (result[current]&&!result[1-current]?tx('通過','Pass'):tx('未過','Fail'))+'</td></tr>';
 }).join('');
 put('pairs','<table><thead><tr><th>'+tx('讀法','Read')+'</th><th>'+tx('錄音 1','File 1')+'</th><th>'+tx('錄音 2','File 2')+'</th><th>'+tx('兩段全對','Both')+'</th></tr></thead><tbody>'+rows+'</tbody></table>'+
 '<div class="tip">'+tx('<b>看中間兩列。</b> 同一檔案、寫入器和呼叫次數。Early 讓寫入器看第一題，Rebind 改看現在這一題。','<b>Compare the middle rows.</b> Same bytes, writer and number of calls. Early sees the first question. Rebind sees the current one.')+'</div>'+
 '<p class="small">'+tx('Matched 只保留第一題的四個向量。Direct 直接讀解開的特徵。','Matched keeps four vectors written for the first question. Direct reads recovered features.')+'</p>');
 put('settings',chooser('s',tx('種子','Fit'),data.seeds)+chooser('o',tx('選項順序','Order'),['A Yes · B No','A No · B Yes']));
 $('detail').href=link('tab=read&m='+key+'&g=1&s='+data.seeds[state.s]+'&o='+state.o+'&a=0&b=0&i='+state.w+'&t='+state.q);
 text('detail',tx('查完整 80 組 →','Explore all 80 groups →'));
 text('aggregate',tx('同樣的保存容量，換題後能答對多少？','What changes at the same storage budget?'));
 text('caption',tx('熟悉名稱，80 組全新聲源。兩段都對的比率，依開發資料選定讀法。差距單位為百分點，括號為整組重抽的 95% 區間。','80 new groups with familiar names. Both files must be correct. Read policy fixed on earlier data. Changes in percentage points with 95% group-bootstrap intervals.'));
 put('aggregateCards',models.map(m=>{
   const x=data.models[m],p=x.policy==='direct'?3:2;
   return '<div class="panel result"><div class="flex"><h3>'+x.name+'</h3><span class="small">'+x.kb+' KiB · Matched → '+names[p]+'</span></div>'+
     '<div class="change"><span>'+fmt(x.scores[0])+'% → </span><b>'+fmt(x.scores[p])+'%</b></div>'+
     '<div class="small">'+tx('換題 ','New ')+interval(x.effect)+' &nbsp; · &nbsp; '+tx('原題 ','Original ')+interval(x.retention)+'</div>'+
     '<p class="small">'+tx('Early 到 Rebind 的換題增益 ','Early to Rebind alone ')+interval(x.delta)+' pp</p></div>';
 }).join(''));
 text('limit',tx('檔案和四個 BF16 向量一樣大。主測試分別讀 256 或 51 個聲學位置，縮到 128 或 8 個也能通過。若每次只准讀四個位置，兩者都沒保住原題成績。','Each file fits in the bytes of four BF16 vectors. The main reads use 256 or 51 acoustic positions. Shorter reads of 128 or 8 also pass. Both readers fail retention at four positions.'));
 text('tryMore',tx('還有哪些地方會失敗？','Where does it still fail?'));
 const cards=[
  ['tab=recover&m=dasheng&pool=0&axis=0&mix=60',tx('改變常問的聲音','Change the question mix'),tx('平均有進步，為何管風琴的題目可能退步？','When can performance fall on organ questions despite an average gain?')],
  ['tab=suffix&m=qwen&pool=2&word=1',tx('同一份檔案，三道問題','Three questions, one file'),tx('兩道是非題加上一題短答。Qwen 在人寫問題上少傳的資料量不到三成。','Add a short answer to two binary replies. On human questions, Qwen misses the 30% savings target.')],
  ['tab=words&m=dasheng&item=28&ties=low',tx('風、水，還是風扇？','Wind, water or a fan?'),tx('三人各給不同回答。換一個參考答案，重算整批的保留程度。','Three listeners disagree. Change the reference and recalculate retention on all 328 prompts.')]
 ];
 put('paths',cards.map(([h,t,desc])=>'<a class="panel" href="'+link(h)+'"><b>'+t+' ↗</b><span class="small">'+desc+'</span></a>').join(''));
 text('source',tx('封存結果離線重播，不含錄音。','Offline replay of stored results. Audio excluded.'));
 try{history.replaceState(null,'','#'+new URLSearchParams({...state,lang:tx('zh','en')}))}catch{}
}
function set(k,v,id){state[k]=v;render();$(id).focus({preventScroll:true})}
$('lang').onclick=()=>set('lang',1-state.lang,'lang');
document.addEventListener('click',e=>{const b=e.target.closest('button[data-k]');if(b)set(b.dataset.k,+b.dataset.v,b.id)});
document.addEventListener('change',e=>{const s=e.target;if(s.matches('select[data-k]'))set(s.dataset.k,+s.value,s.id)});
render();
</script>
</body>
</html>
