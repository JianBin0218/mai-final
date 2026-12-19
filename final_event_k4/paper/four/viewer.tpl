<!doctype html>
<html lang="zh-Hant">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>Four acoustic inputs · When to Bind a Question to Audio Memory</title>
<style>
:root{--ink:#123449;--muted:#496373;--teal:#006e68;--rust:#a54524;--pale:#daf1eb;--line:#cfdcd9;--cream:#f5f6f0;--white:#fff;--accent:#d7a34d}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Noto Sans TC",sans-serif;background:var(--cream)}
main{max-width:1220px;margin:0 auto;padding:18px 30px 32px}
header,section,.flex,.headbox,.rail,.tally,.sound,.titlebar,.pager,.spaced{display:flex;align-items:center;gap:12px}
header,.titlebar,.spaced,.tally{justify-content:space-between}
header{border-bottom:1px solid var(--line);padding:0 0 12px;font-size:12px;font-weight:700;letter-spacing:.04em}
.brand{display:flex;align-items:center;gap:10px}
.sig{display:inline-flex;align-items:center;gap:3px}
.sig b{width:5px;border-radius:1px;background:var(--teal);height:12px}.sig b:nth-child(2){height:22px}.sig b:nth-child(3){height:17px}.sig b:nth-child(4){height:9px}
button,select{font:inherit;border:1px solid #9eb5b9;border-radius:6px;padding:7px 11px;color:var(--ink);background:#fff;cursor:pointer;line-height:1.35;min-height:36px;max-width:100%}
select{padding-right:12px;min-width:0;width:100%}
button{font-weight:620;text-align:center}button:hover,select:hover{border-color:var(--teal);background:#eff9f7}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
button.on{color:white;background:var(--ink);border-color:var(--ink)}
button:disabled{opacity:.48;cursor:default}
#language{flex-shrink:0;white-space:nowrap;padding:5px 13px;font-size:13px}
h1{font-size:clamp(29px,3.15vw,40px);font-weight:750;line-height:1.18;letter-spacing:-.025em;margin:0}
h2{font-size:20px;line-height:1.3;margin:0}
p{margin:0}
.titlebar{padding:24px 0 18px;flex-wrap:wrap}
.lead{margin-top:7px;color:var(--muted);font-size:15px}
.rail{gap:4px;background:#e6ebe8;padding:4px;border-radius:9px;flex-shrink:0}
.rail button:not(.on){background:transparent;border-color:transparent}
.controls{display:flex;align-items:center;justify-content:flex-end;gap:12px;flex-wrap:wrap}
#study{max-width:232px;font-size:14px;font-weight:600;min-height:40px}
#reference{width:auto;font-size:13px;background:#f6f8f7}
@media(max-width:545px){.controls{flex:1 0 100%;gap:8px}#study{max-width:none}.actions label{flex:1 0 100%}}
.grid{display:grid;grid-template-columns:minmax(0,1.82fr) minmax(320px,1fr);gap:18px}
.panel{background:white;border-radius:12px;border:1px solid var(--line);padding:21px 23px;min-width:0}
.pager{gap:6px}.pager button{min-width:37px;padding:6px 9px}
#group{min-width:100px;font-variant-numeric:tabular-nums}
.eyebrow,.hint,.legal,.label{color:var(--muted);font-size:13px}
.eyebrow{font-weight:700;letter-spacing:.05em;font-size:12px;text-transform:uppercase}
.fields{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:10px;margin-top:18px}
.fields.sub{grid-template-columns:1.4fr .65fr 1fr;margin-top:8px}
label{display:grid;gap:4px;min-width:0;font-weight:610;color:var(--muted);font-size:13px}
label select{font-weight:450;font-size:14px}
.prompt{font-size:17px;font-weight:720;margin:16px 0 12px;padding-top:14px;border-top:1px solid var(--line)}
.question{font-weight:720;line-height:1.3;color:var(--teal)}
.pairs{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px}
.sample{display:flex;flex-direction:column;background:#edf3f3;border-radius:6px;padding:9px 11px;min-width:0}
.sound{gap:5px;flex-wrap:wrap;margin:4px 0;color:var(--muted);font-weight:500;font-size:15px}
.change{color:var(--ink);font-weight:750;overflow-wrap:anywhere}.sound i{color:#718897;font-style:normal}
.truth{margin-top:auto;color:var(--teal);font-size:13px;font-weight:640}
.sample audio{width:100%;min-width:0;height:35px;margin:7px auto 1px}
.sample button{padding:5px 7px;border-color:var(--line);font-size:13px;margin-top:6px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px 4px;text-align:center;font-size:14px;border-bottom:1px solid #dfebec}
th{color:var(--muted);font-size:12px;font-weight:570}
th:first-child,td:first-child{text-align:left}
td:first-child{font-weight:630}
td:last-child{font-weight:700}
.good{color:#00645f}.bad{color:#9e3919}
.mark{font-weight:700;display:inline-block;min-width:14px}
tr.accent{background:#e3f4ef}
tr.accent td:first-child{padding-left:8px}
tr.accent td:last-child{padding-right:8px}
.spaced.actions{gap:8px;justify-content:flex-start;flex-wrap:wrap;margin:13px 0 9px}
.actions button{border:0;background:#e9eeef;font-size:13px;color:var(--ink)}
.actions button:hover{background:#d6e9e5}
.big{font-size:42px;letter-spacing:-.04em;font-weight:730;color:var(--teal);font-variant-numeric:tabular-nums;line-height:1.3}
.legend{border-bottom:1px solid var(--line);margin-bottom:14px;padding:3px 0 14px}
.readouts{margin:15px 0;padding:10px 0;border-bottom:1px solid var(--line)}
.tally{gap:12px;font-size:14px;margin-bottom:12px}
.tally span{font-weight:520}.tally b{font-variant-numeric:tabular-nums;text-align:right}
.track{height:8px;background:#edf2f1;position:relative;margin-bottom:14px;border-radius:2px}
.track>i{display:block;position:absolute;top:0;bottom:0;background:#6e8ea2;border-radius:2px}
.track .dot{border-left:1.5px dashed #795115;position:absolute;top:-5px;bottom:-5px}
.tally.bar{margin:0 0 4px}
.note{font-size:14px;color:var(--muted);line-height:1.55}
.take{color:var(--ink);padding:11px 13px 11px 14px;background:#f6f8f7;border-left:3px solid var(--teal);font-size:14px}
#aside{font-variant-numeric:tabular-nums}
#size{color:var(--muted);font-size:13px;margin-top:14px}
details{border-top:1px solid var(--line);margin:19px 0 8px;padding:12px 3px 5px}
summary{cursor:pointer;display:list-item;font-weight:660}
details p{max-width:920px;margin:12px 0}
code{font-size:12px;overflow-wrap:anywhere}
.legal{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}
@media(max-width:1020px){.grid{grid-template-columns:minmax(0,1.56fr) minmax(290px,1fr)}.panel{padding:17px}.titlebar{padding-top:18px}main{padding:14px 18px 28px}}
@media(max-width:890px){main{max-width:730px}.grid{grid-template-columns:minmax(0,1fr)}.fields{gap:8px}.rail button{font-size:14px}.titlebar{gap:16px}}
@media(max-width:545px){main{padding:12px 10px 22px}.panel{padding:14px}.brand{font-size:11px;letter-spacing:0;gap:7px}.eyebrow{font-size:11px}.fields{grid-template-columns:minmax(0,1fr);gap:6px;margin-top:10px}.fields.sub{grid-template-columns:1fr .6fr}.fields.sub label:last-child{grid-column:span 2}.sample{padding:8px 9px}.spaced{flex-wrap:wrap;gap:6px}.sound{font-size:14px}.pager{gap:5px}.panel h2{font-size:18px}td,th{font-size:12px;padding:6px 2px}td:first-child{max-width:100px}body{font-size:14px}.lead{font-size:14px}.rail{width:100%}.rail button{flex:1;padding:7px 6px}.actions button{font-size:12px;padding:7px}.note{font-size:13px}.tally{font-size:13px}.pairs{gap:6px}.legal{font-size:11px}.titlebar h1{font-size:26px}}
</style>
<body>
<main>
<header><div class="brand"><span class="sig" aria-hidden="true"><b></b><b></b><b></b><b></b></span>When to Bind a Question to Audio Memory</div><button id="language">English</button></header>
<div class="titlebar"><div><h1 id="title"></h1><p class="lead" id="lead"></p></div>
<div class="controls"><select id="study"></select><div class="rail"><button id="qwen">Qwen2-Audio</button><button id="dasheng">MiDashengLM</button></div></div></div>
<div class="grid">
<article class="panel">
<div class="spaced"><h2 id="pairTitle"></h2><div class="pager"><button id="back">←</button><select id="group"></select><button id="next">→</button></div></div>
<div class="fields">
<label><span id="previousText"></span><select id="previous"></select></label>
<label><span id="targetText"></span><select id="target"></select></label>
</div>
<div class="fields sub">
<label><span id="heldText"></span><select id="held"></select></label>
<label><span id="seedText"></span><select id="seed"></select></label>
<label><span id="layoutText"></span><select id="layout"></select></label>
</div>
<div class="prompt"><span class="question" id="prompt"></span></div>
<div class="pairs" id="samples"></div>
<table><thead><tr id="thead"></tr></thead><tbody id="answers" aria-live="polite"></tbody></table>
<div class="spaced actions"><label><select id="reference"></select></label><button id="rescue"></button><button id="miss"></button><button id="swap"></button></div>
<p class="hint" id="tip"></p>
</article>
<aside class="panel" id="aside">
<p class="eyebrow" id="n"></p><h2 id="headline"></h2>
<div class="legend" id="mainRate"></div>
<div id="bars"></div>
<p class="hint" id="baseline"></p>
<div class="readouts" id="stats"></div>
<p class="take" id="explain"></p>
<p id="size"></p>
</aside>
</div>
<details id="notes"><summary id="how"></summary><div class="note" id="method"></div><code id="hash"></code></details>
<div class="legal"><span id="credit"></span><span>Multimodal AI Final Project</span></div>
</main>
<script id="data" type="application/json">@@PAYLOAD@@</script>
<script>
'use strict';
const archive=JSON.parse(document.getElementById('data').textContent);
let split='fresh',data=archive.fresh,against='matched';
const $=id=>document.getElementById(id);
let lang='zh',model='qwen',g=0,q=2,a=0,b=0,s=0,l=0;
const text=(zh,en)=>lang==='zh'?zh:en;
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const strip=t=>t.replace(/^Can you hear /,'').replace(/\?$/,'');
const fmt=x=>x.toFixed(2)+'%';
const point=x=>(x>0?'+':'')+x.toFixed(2);
const tag=(id,v)=>{$(id).textContent=v};
let methods=Object.keys(data.models.qwen.readers);
const held=()=>split==='transfer';
const clips=(q,b)=>q<2?[b,b+2]:[b*2,b*2+1];
const initial=(q,a)=>q<2?2+a:a;
const yes=(q,c)=>q<2?q===Math.floor(c/2):q-2===c%2;
const pairData=(k,group,target,first,held,seed,layout,own=false)=>{
  const r=data.models[model].readers[k],i=own?target:initial(target,first);
  return clips(target,held).map(c=>{
    let ix=(group*r.n+(r.n===1?0:seed))*4+c;
    if(k==='matched')ix=ix*4+i;
    const code=r.letters[(ix*4+target)*2+layout];
    if(!'AB='.includes(code))throw Error('Missing decision');
    const response=(code==='B'?1:0)===layout;
    return {ok:response===yes(target,c),value:response,letter:code};
  });
};
function totals(k){
  const r=data.models[model].readers[k];
  let hit=0,n=0,original=0;
  for(let u=0;u<data.groups.length;u++)for(let t=0;t<4;t++)for(let i=0;i<2;i++)for(let keep=0;keep<2;keep++)
   for(let j=0;j<r.n;j++)for(let o=0;o<2;o++){
      n++;if(pairData(k,u,t,i,keep,j,o).every(v=>v.ok))hit++;
      if(!i && pairData(k,u,t,i,keep,j,o,true).every(v=>v.ok))original++;
   }
  if(Math.abs(100*hit/n-r.p)>1e-7 || Math.abs(200*original/n-r.m)>1e-7)throw Error('Group recount mismatch');
  return {n,hit,original};
}
function label(k){
  return {matched:text('依首題寫入','Matched'),old4:text('四段平均','Four segments'),
    full:text('完整讀取','Full record'),current:text('當前題選取','Current cue'),
    frame:text('固定四向量','Fixed four'),keys:text('只換打分','Keys only'),values:text('只換特徵','Values only'),
    fixed:held()?text('完整特徵','Wide'):text('固定四向量','Fixed four')}[k];
}
function setSelect(id,options,value){
 $(id).replaceChildren(...options.map(([k,t])=>new Option(t,String(k))));
 $(id).value=String(value);
}
function attachAudio(sample){
 if(!sample.audio)return;
 const cards=Array.from($('samples').children);
 const players=clips(q,b).map((c,k)=>{
   const el=document.createElement('audio');
   el.src=sample.audio[c];el.controls=true;el.preload='metadata';el.volume=0.65;
   const title=(k?'II':'I');
   el.setAttribute('aria-label',text('錄音 ','Recording ')+title);
   cards[k].append(el);
   const btn=document.createElement('button');
   btn.textContent=text('▶ 聽替換段 ','▶ Play changed half ')+title;
   btn.onclick=async()=>{
     el.currentTime=q<2?0:5.25;
     el.ontimeupdate=()=>{if(q<2 && el.currentTime>=5){el.pause();el.ontimeupdate=null}};
     try{await el.play()}catch(e){if(e.name!=='AbortError')btn.textContent=text('請檢查錄音路徑','Check audio path')}
   };
   el.onpause=()=>{el.ontimeupdate=null};
   cards[k].append(btn);
   return el;
 });
 for(const el of players)el.onplay=()=>{for(const peer of players)if(peer!==el)peer.pause()};
}
function display(){
 document.querySelectorAll('#samples audio').forEach(el=>el.pause());
 const r=data.models[model],m=r.readers,ref=m.matched.m;
 for(const k of ['qwen','dasheng']){
   $(k).className=k===model?'on':'';
   $(k).setAttribute('aria-pressed',String(k===model));
 }
 tag('title',text('四個向量，換個問題','Four vectors, a different question'));
 tag('lead',text('只替換一種聲音。兩段都答對才算成功。','Replace one sound. The answer must be right on both recordings.'));
 tag('language',text('English','繁體中文'));
 $('study').setAttribute('aria-label',text('測試資料','Study'));
 setSelect('study',[['fresh',text('訓練用過的名稱','Familiar names')],['transfer',text('訓練沒用過的名稱','Withheld names')]],split);
 $('reference').setAttribute('aria-label',text('搜尋案例的比較對象','Reference for example search'));
 setSelect('reference',methods.filter(k=>k!=='fixed').map(k=>[k,text('對照 ','Compare to ')+label(k)]),against);
 tag('pairTitle',text('逐題檢查','Inspect a pair'));
 $('group').setAttribute('aria-label',text('聲源組','Source quartet'));
 $('back').setAttribute('aria-label',text('上一組','Previous quartet'));
 $('next').setAttribute('aria-label',text('下一組','Next quartet'));
 const sample=data.groups[g],st=sample.stems;
 const other=q<2?2:0;
 setSelect('group',data.groups.map((v,i)=>[i,(i+1)+' / '+data.groups.length]),g);
 setSelect('previous',[0,1].map(i=>[i,strip(st[other+i])]),a);
 setSelect('target',[0,1,2,3].map(i=>[i,strip(st[i])]),q);
 setSelect('held',[0,1].map(i=>[i,strip(st[other+i])]),b);
 setSelect('layout',[[0,'A Yes · B No'],[1,'A No · B Yes']],l);
 setSelect('seed',data.seeds.map((v,i)=>[i,v]),s);
 tag('previousText',text('首題問什麼','First question asks about'));
 tag('targetText',text('現在問什麼','Current question asks about'));
 tag('heldText',text('不變的聲音','Sound held fixed'));
 tag('layoutText',text('選項順序','Answer order'));
 tag('seedText',text('訓練種子','Fit seed'));
 tag('prompt',st[q]);
 const truth=y=>text(y?'有':'沒有',y?'Yes':'No');
 $('samples').innerHTML=clips(q,b).map((c,k)=>{
   const sounds=[Math.floor(c/2),2+c%2].map(i=>'<span class="'+(Math.floor(q/2)===Math.floor(i/2)?'change':'')+'">'+esc(strip(st[i]))+'</span>');
   return '<div class="sample"><span class="eyebrow">'+text('錄音 ','Recording ')+(k?'II':'I')+'</span><div class="sound">'+sounds.join('<i>→</i>')+'</div><div class="truth">'+text('正解　','Correct · ')+truth(yes(q,c))+'</div></div>';
 }).join('');
 attachAudio(sample);
 $('thead').innerHTML=[text('讀取方式','Readout'),'I','II',text('成對','Pair')].map(t=>'<th>'+t+'</th>').join('');
 $('answers').innerHTML=methods.map(k=>{
   const v=pairData(k,g,q,a,b,s,l),ok=v.every(y=>y.ok);
   const cells=v.map(y=>'<td class="'+(y.ok?'good':'bad')+'"><span class="mark">'+(y.ok?'✓':'×')+'</span> '+truth(y.value)+' <small>'+(y.letter==='='?'A*':y.letter)+'</small></td>');
   return '<tr data-row="'+k+'" class="'+(k==='fixed'?'accent':'')+'"><td>'+label(k)+'</td>'+cells.join('')+'<td class="'+(ok?'good':'bad')+'">'+(ok?text('成功','Pass'):text('失敗','Miss'))+'</td></tr>';
 }).join('');
 tag('rescue',text('找改善案例','Find a recovery'));
 tag('miss',text('找退步案例','Find a regression'));
 tag('swap',text('只換首題','Flip first question'));
 tag('tip',text('只換首題時，兩段音訊和當前題都不變。A* 表示同分，依原規則選 A。','Flip the first question without changing the pair or the current question. A* marks a tie resolved as A.'));
 tag('n',text(data.groups.length+' 組新聲源 · '+data.seeds.length+' 次訓練',data.groups.length+' fresh quartets · '+data.seeds.length+' fits'));
 tag('headline',held()?text('Wide 成對答對率','Wide paired accuracy'):text('固定四向量的成對正確率','Fixed paired accuracy'));
 const counts=totals('fixed');
 $('mainRate').innerHTML='<div class="big">'+fmt(m.fixed.p)+'</div><p class="hint">'+text('換題後答對 ','Correct after a change · ')+counts.hit.toLocaleString('en-US')+' / '+counts.n.toLocaleString('en-US')+text(' 次成對試驗',' paired trials')+'</p>';
 $('bars').innerHTML=methods.map(k=>{
  const p=m[k].p;
  return '<div class="tally bar"><span>'+label(k)+'</span><b>'+fmt(p)+'</b></div><div class="track"><i style="width:'+p+'%;background:'+(k==='fixed'?'var(--teal)':k==='matched'?'var(--rust)':'#6c899b')+'"></i><span class="dot" style="left:'+ref+'%"></span></div>';
 }).join('');
 tag('baseline',text('虛線代表首題寫入後回答原題的成對率 ','Dashed line · original-question accuracy for the first writer ')+fmt(ref));
 const row=(label,v)=>'<div class="tally"><span>'+label+'</span><b>'+v+'</b></div>';
 const delta=(pts,ci)=>point(pts)+(ci?'<br><small>['+point(ci[1])+', '+point(ci[2])+']</small>':'');
 const contrast=(key,description)=>row(description,delta(m.fixed.p-m[key].p,r.ci['vs_'+key]));
 $('stats').innerHTML=contrast('matched',text('換題較首題寫入（點）','New vs. Matched (pp)'))
   +row(text('原題較首題寫入（點）','Original vs. Matched (pp)'),delta(m.fixed.p-ref,r.ci.delta_M))
   +(against==='matched'?'':contrast(against,text('換題較','New vs. ')+label(against)+text('（點）',' (pp)')));
 tag('explain',held()?text('同一個模型、同一段聲音。先分別替換決定權重的分數和被加權的特徵，再同時替換兩者。最後存下的仍是四個向量。','The encoder output stays fixed. Change the scores that set the weights, the features being averaged, or both. Each file still holds four vectors.'):text('先把整段聲音存成四個向量。提問時只讀這四個向量，無須記住第一題或重新聽音訊。','The writer saves four embeddings before any question. One call reads them without the first question or the original recording.'));
 tag('size',(model==='qwen'?'32 KiB · 4 × 4,096':'28 KiB · 4 × 3,584')+' BF16 · '+text('每段 10.25 秒','10.25 s per recording'));
 tag('how',text('計分、對照與適用範圍','Scoring, controls and scope'));
 const notes=[
 text('每組有四個聲源，分成前後兩對候選聲音。選定其中一半不變，替換另一半。首題問不變的那一半，當前問題問被替換的聲音。每段獨立判定，兩段必須一有一無，而且方向正確。','A quartet supplies two possible sounds for each half. Hold one half fixed and substitute the other. The first question concerns the fixed half. The current question concerns the changed half. Both answers must be correct independently.'),
 text('每組有八對比較，每對可以搭配兩種首題、兩種選項順序和各別訓練。差距以百分點計。重複次數不等於獨立錄音數。括號為以整組聲源重抽 20,000 次的 95% 區間。','Each quartet has eight pairs with two possible first questions, two answer orders and repeated training fits. The trials are dependent. Differences are in percentage points. Intervals use 20,000 resamples of complete source quartets.'),
 held()?text('固定四向量先把編碼器特徵投影並壓成四位元，再計算注意力和加權平均。「只換打分」使用原始特徵計算注意力分數。「只換特徵」沿用原權重，直接加權原始特徵。Wide 在兩步都使用原始特徵。每次提問都只讀四個向量。','Fixed four scores and pools four-bit projected features. Keys only computes attention scores from the original features. Values only uses the original features for pooling with the old weights. Wide uses the original features for both. Each question reads four embeddings.'):text('完整讀取和四段平均都使用同容量的四位元檔案。四段平均會先選出讓段內誤差最小的分界。Qwen 使用兩次模型呼叫，MiDashengLM 使用一次。當前題選取先掃過所有資料再取四個向量。固定四向量在寫入時就已完成選取。兩者用相同的時間位置和注意力權重修正。','Full and four-segment reads start with four-bit features of equal file size. The segments minimize within-segment error. Qwen uses two calls, MiDashengLM one. Current cue scans the whole record for each request. Fixed four finishes pooling at ingestion. Both use the same timing and attention-mass adjustments.'),
 held()?text('這批錄音和上傳者都沒用過。題目名稱沿用較早評估的詞彙，未出現在寫入器訓練中。無法排除預訓練或相關概念的影響。','These recordings and uploaders are new. The question stems occurred in earlier evaluations and were withheld from writer fitting. Related concepts or pretraining exposure remain possible.'):text('這裡顯示既有作答紀錄，可以找出成功和失敗的例子。聲音名稱在訓練中出現過。這項測試無法代表任意長度、未見名稱或自由對話。','This display replays logged choices, including failures. Sound names occurred in training. These results apply to controlled substitutions, familiar names and a fixed duration.')
 ];
 $('method').innerHTML=notes.map(t=>'<p>'+esc(t)+'</p>').join('');
 tag('hash','SHA-256 · '+r.sha);
 tag('credit',sample.audio?text('本機試聽 · FSD50K 混音僅供人耳比對，模型答案來自封存分數。','Local audio · Listen to the FSD50K mixtures. All decisions come from archived scores.'):text('離線展示 · 由封存的原生選項結果重算','Offline replay · recomputed from archived native decisions'));
 document.documentElement.lang=lang==='zh'?'zh-Hant':'en';
}
function findCase(want){
 const all=data.groups.length*data.seeds.length*32;
 const start=(((((g*4+q)*2+b)*2+a)*data.seeds.length+s)*2+l);
 for(let j=1;j<=all;j++){
  let x=(start+j)%all;
  const ol=x%2;x=Math.floor(x/2);const os=x%data.seeds.length;x=Math.floor(x/data.seeds.length);
  const oa=x%2;x=Math.floor(x/2);const ob=x%2;x=Math.floor(x/2);const oq=x%4;const og=Math.floor(x/4);
  const hit=k=>pairData(k,og,oq,oa,ob,os,ol).every(y=>y.ok);
  if(hit('fixed')===want && hit(against)!==want){
    g=og;q=oq;a=oa;b=ob;s=os;l=ol;display();return true;
  }
 }
 $(want?'rescue':'miss').disabled=true;
 return false;
}
function selectStudy(key){
 split=key;data=archive[key];methods=Object.keys(data.models[model].readers);
 against=held()?'frame':'matched';g=0;q=2;a=b=s=l=0;
 $('miss').disabled=$('rescue').disabled=false;display();
}
$('study').onchange=()=>selectStudy($('study').value);
$('reference').onchange=()=>{against=$('reference').value;$('miss').disabled=$('rescue').disabled=false;display()};
$('language').onclick=()=>{lang=lang==='zh'?'en':'zh';display()};
for(const k of ['qwen','dasheng'])$(k).onclick=()=>{
 model=k;$('miss').disabled=$('rescue').disabled=false;display();
};
function setGroup(step){g=(g+step+data.groups.length)%data.groups.length;display()}
$('back').onclick=()=>setGroup(-1);$('next').onclick=()=>setGroup(1);
$('swap').onclick=()=>{a=1-a;display()};
$('rescue').onclick=()=>findCase(true);
$('miss').onclick=()=>findCase(false);
for(const id of ['group','target','held','previous','seed','layout']){
 $(id).onchange=()=>{const v=Number($(id).value);
   if(id==='group')g=v;if(id==='target')q=v;if(id==='held')b=v;if(id==='previous')a=v;if(id==='seed')s=v;if(id==='layout')l=v;
   display();
 };
}
for(const dataset of Object.values(archive)){
 data=dataset;
 for(const m of ['qwen','dasheng']){model=m;for(const k of Object.keys(data.models[m].readers))totals(k)}
}
// The guide links to two illustrations picked after scoring, one gain and one loss.
function openExample(){
 const [key,language]=location.hash.slice(1).split('-');
 lang=language==='en'?'en':'zh';
 model='qwen';
 const example=key==='phone'?[78,2]:key==='cutlery'?[74,0]:null;
 if(!example){selectStudy(key==='transfer'?'transfer':'fresh');return}
 split='transfer';data=archive[split];methods=Object.keys(data.models[model].readers);
 [g,q]=example;a=b=1;s=l=0;against='frame';
 $('miss').disabled=$('rescue').disabled=false;display();
}
window.addEventListener('hashchange',openExample);
openExample();
</script>
</body></html>
