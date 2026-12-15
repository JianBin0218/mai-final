<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src data:">
<title>音訊記憶 · When to Bind a Question to Audio Memory</title>
<style>
:root{--ink:#123349;--teal:#00695e;--red:#a9441e;--pale:#e0f2ed;--peach:#fce9dd;--soft:#f3f7f6;--line:#cadbdc;--quiet:#486072;--white:white}
*{box-sizing:border-box}body{margin:0;background:#f8faf8;color:var(--ink);font:16px/1.55 Inter,Arial,"PingFang TC","Noto Sans TC",system-ui,sans-serif}button,select{min-height:41px;background:#fff;border:1px solid #abc1c3;padding:8px 14px;font:inherit;font-weight:610;color:inherit;border-radius:9px;cursor:pointer}button:hover,select:hover{border-color:var(--teal);box-shadow:0 1px 4px #023c4012}button:focus-visible,select:focus-visible,summary:focus-visible,input:focus-visible{outline:3px solid #ffac47;outline-offset:3px}button[aria-pressed=true],button.accent{background:var(--teal);color:#fff;border-color:var(--teal)}p,h1,h2,h3{margin:0}main{max-width:1060px;padding:0 26px;margin:auto}header,nav,.title-line,.row,.row-in,.score-title,footer,.line{display:flex;align-items:center;justify-content:space-between;gap:12px}header{margin:18px 0 20px}header strong{font-size:1rem;letter-spacing:.02em}.icon{display:inline-flex;align-items:center;gap:3px;vertical-align:middle;margin-right:10px;height:22px}.icon i{height:10px;width:4px;border-radius:4px;background:var(--teal)}.icon i:nth-child(2){height:22px}.icon i:nth-child(3){height:16px}.icon i:last-child{height:7px}header button{font-size:13px;min-height:34px}nav{padding-top:12px;border-top:1px solid var(--line);display:grid;grid-template-columns:repeat(3,1fr);gap:8px}nav button{text-align:left;border-color:#e3ebea;background:#edf3f1;padding:10px 14px;font-size:15px}nav button span{font-size:.86em;margin-right:10px;color:var(--quiet);font-variant-numeric:tabular-nums}nav button[aria-pressed=true] span{color:#c5f4e4}.title-line{align-items:end;margin:25px 0 18px;flex-wrap:wrap}.tag{color:var(--teal);font-size:13px;font-weight:750}h1{font-size:clamp(1.6rem,4vw,2.3rem);font-weight:720;letter-spacing:-.037em;line-height:1.35;margin:4px 0}h2{font-size:1.18rem}p.description,.small,small,footer{color:var(--quiet);font-size:14px}h1+p{font-size:15px;color:var(--quiet)}.track-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.panel,.track{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px}.track{padding:16px 19px}.stamp{display:flex;align-items:center;justify-content:center;font-size:18px;font-weight:720;color:var(--ink);background:var(--soft);width:35px;height:35px;border-radius:50%}.row-in{gap:8px}.play{display:inline-flex;gap:8px;align-items:center;font-size:14px;min-height:36px;padding:6px 11px}.skip{padding:6px 7px;min-height:36px;font-size:13px}.mono,td,th,output{font-variant-numeric:tabular-nums}.mono,output{font-family:Consolas,ui-monospace,monospace;font-size:13px}.wave svg{display:block;width:100%;height:79px}.wave{position:relative;margin:12px 0 5px}.wave input{cursor:pointer;position:absolute;inset:0;width:100%;margin:0;opacity:.001}.wave:focus-within{outline:2px solid var(--teal);border-radius:8px}.subtitles{display:grid;grid-template-columns:1fr 1fr;gap:10px;font-size:13px;color:var(--quiet)}.subtitles span:last-child{color:var(--teal);font-weight:620}.prompt{margin:16px 0}.prompt .row{flex-wrap:wrap}.stack{display:flex;gap:8px;flex-wrap:wrap}.quiet{color:var(--quiet);border-color:transparent;font-size:14px}#result{margin-top:18px}#result[hidden]{display:none}.verdict{background:var(--pale);border-left:4px solid var(--teal);border-radius:3px 9px 9px 3px;padding:10px 16px;display:flex;flex-wrap:wrap;align-items:center;gap:7px 16px;margin:0 0 16px;font-size:15px}.verdict button{color:var(--teal);margin-left:auto;background:none;font-size:14px;min-height:30px;border-color:transparent;padding:5px}.scenario{margin-top:10px;background:#f6f8f7;padding:10px 14px;display:flex;align-items:center;gap:8px 16px;flex-wrap:wrap;border-radius:10px}.scenario button{min-height:35px;padding:5px 10px;font-size:14px}.scenario .small{font-weight:bold}.score-title{margin:14px 0 5px;align-items:start;flex-wrap:wrap}#story{max-width:76ch;margin:12px 0;color:var(--ink);line-height:1.65}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;table-layout:fixed;text-align:left}th,td{padding:9px 7px;line-height:1.4;border-bottom:1px solid #dce8e8;vertical-align:middle;text-align:center}th{font-weight:600;font-size:13px;color:var(--quiet)}td{font-size:15px}th:first-child,td:first-child{text-align:left;width:40%}th:last-child,td:last-child{width:17%;text-align:right}td small{display:inline;color:var(--quiet);margin-left:10px;font-size:13px}.ans{display:inline-block;font-size:14px;min-width:45px;text-align:center;padding:3px 9px;border-radius:6px;font-weight:650}.ok{color:var(--teal);background:var(--pale)}.bad{color:var(--red);background:var(--peach)}.strong{color:var(--teal)}tr.last{background:#f3f8f7}.tip{font-size:13px;color:var(--quiet);margin-top:8px}details{margin-top:14px;font-size:14px}summary{cursor:pointer;font-weight:650;color:var(--teal)}.row-detail{display:flex;gap:16px;margin:12px 0}label{color:var(--quiet)}select{margin-left:8px;min-height:35px;padding:4px 10px}code{font-family:Consolas,ui-monospace,monospace;font-size:12px;overflow-wrap:anywhere}.ledger{display:grid;grid-template-columns:1fr 1fr;gap:16px}footer{border-top:1px solid var(--line);padding:15px 0 25px;margin-top:20px;flex-wrap:wrap;font-size:13px}#message{color:var(--red)}.track.active{border-color:var(--teal);box-shadow:0 0 0 2px #00695e20}
@media(max-width:760px){main{padding:0 14px}.track-grid{grid-template-columns:1fr;gap:9px}.wave svg{height:59px}.wave{margin-top:7px}header{margin:12px 0}.title-line{margin:15px 0 13px}.panel,.track{padding:13px}nav{gap:5px}nav button{font-size:13px;padding:7px 9px;line-height:1.38}nav button span{display:block}.row,.row-in{gap:6px}.scenario{padding:10px}.scenario button{text-align:left}th,td{font-size:13px;padding:8px 2px}th:first-child,td:first-child{width:31%}th:last-child,td:last-child{width:21%}td small{display:block;margin:2px 0 0;font-size:11px}.ans{min-width:32px;font-size:13px;padding:2px 4px}.ledger{grid-template-columns:1fr}header strong{font-size:14px}.verdict{padding:10px 12px}.stamp{height:30px;width:30px;font-size:16px}.row-detail{gap:7px;flex-wrap:wrap}.title-line .small{font-size:13px}.tip{line-height:1.55}.subtitles{font-size:12px}h1+p{font-size:14px}}
@media(max-width:410px){.play,.skip{font-size:12px;padding:5px 8px}.icon{margin-right:4px;gap:2px}.icon i{width:3px}.stamp{width:26px;height:26px}.prompt .stack{width:100%}.prompt button{flex:1;padding:7px 9px;font-size:14px}.prompt button.quiet{flex:auto}th,td{overflow-wrap:break-word}output{font-size:12px}}
</style>
</head>
<body>
<main>
<header><strong><span class="icon" aria-hidden="true"><i></i><i></i><i></i><i></i></span><span id="brand"></span></strong><button id="lang">English</button></header>
<nav id="tabs" aria-label="Cases"></nav>
<div class="title-line"><div><div class="tag" id="tag"></div><h1 id="target"></h1><p id="source"></p></div><span class="small" id="reader"></span></div>
<section class="track-grid" id="sounds"></section>
<div id="message" role="alert"></div>
<section class="panel prompt" id="prompt"></section>
<section class="panel" id="result" hidden>
<div class="verdict" id="answer" role="status"></div>
<h2 id="how"></h2>
<div class="scenario" id="initial"></div>
<div class="score-title"><h2 id="scoreTitle"></h2><span class="small" id="sample"></span></div>
<div class="table-wrap"><table id="outcomes"></table></div>
<p id="story"></p>
<p class="tip" id="limits"></p>
<details id="audit"><summary id="more"></summary>
<div class="row-detail"><label><span id="fitText"></span><select id="fit"></select></label><label><span id="orderText"></span><select id="order"></select></label></div>
<div id="logits" class="ledger"></div>
<p id="auditText" class="tip"></p>
</details>
</section>
<footer><span>Multimodal AI Final Project</span><span id="note"></span></footer>
</main>
<script type="application/json" id="data">@@DATA@@</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const set=(id,s)=>$(id).textContent=s;
const html=(id,s)=>$(id).innerHTML=s;
const pick=(a,b)=>en?b:a;
let en=false,page=0,first=0,seed=0,order=0,guess=null,players=[];
const current=()=>DATA.cases[page];
const name=i=>i?'B':'A';
const targetZh=['哪一段有鍵盤打字聲？','哪一段有尖細的吱吱聲？','哪一段有管風琴聲？'];
const targetEn=['Which clip contains typing?','Which clip contains a squeak?','Which clip contains an organ?'];
const labels=[['笑聲','火車','鍵盤打字','引擎運轉'],['叮噹聲','嘶嘶聲','吱吱聲','咯咯作響'],['鋼琴','尖叫','彈指','管風琴']];
const category=()=>[
  pick('換題','Change the question'),pick('救回','Recover a pair'),pick('失敗','Find a failure')];
const title=()=>[pick('熟悉的名稱','Familiar names'),pick('新名稱','New names'),pick('先前保留的名稱','Earlier withheld names')][page];
const stem=(j)=>en?current().first[j]:'有'+labels[page][j]+'嗎？';
const card=i=>'track'+i;
function togglePlay(i){
  const p=players[i];
  $('play'+i).innerHTML=p.paused?'▶ '+pick('播放','Play'):'Ⅱ '+pick('暫停','Pause');
  $('play'+i).setAttribute('aria-pressed',String(!p.paused));
  $(card(i)).classList.toggle('active',!p.paused);
}
function pauseAll(exclude){
  players.forEach((p,j)=>{if(exclude!==j)p.pause()});
}
function play(i,second){
  const p=players[i];
  if(second)p.currentTime=5.25;
  if(!second&&!p.paused){p.pause();return}
  pauseAll(i);set('message','');
  p.play().catch(e=>{if(e.name!=='AbortError')set('message',pick('這個瀏覽器無法播放 WAV。','This browser cannot play the WAV audio.'))});
}
function clock(i){
  const p=players[i];
  const t=Math.min(10.25,p.currentTime);
  set('time'+i,t.toFixed(1)+' s');
  let x=(410*t/10.25).toFixed(3);
  for(const a of ['x1','x2'])$('line'+i).setAttribute(a,x);
  $('seek'+i).value=t;
}
function wave(rec,i){
  const bars=rec.samples.map((z,t)=>{
    const h=Math.max(1,z*.34);
    return '<path stroke="'+(t<105?'#8fa8b3':'#087a6f')+'" stroke-width="1.45" d="M'+(t*2+1)+' '+(40-h)+'v'+(2*h)+'"/>';
  }).join('');
  return '<div class="wave"><svg viewBox="0 0 410 80" preserveAspectRatio="none" aria-hidden="true"><rect x="210" width="200" height="80" rx="6" fill="#e6f3ef"/>'+bars+
    '<line id="line'+i+'" x1="0" x2="0" y1="0" y2="80" stroke="#aa471f" stroke-width="2.8"/></svg>'+
    '<input aria-label="'+pick('跳到錄音內的位置','Seek in clip')+' '+name(i)+'" type="range" min="0" max="10.25" step="0.01" value="0" id="seek'+i+'"></div>';
}
function tracks(){
  const e=current();
  html('sounds',e.evidence.map((v,i)=>
    '<article id="'+card(i)+'" class="track"><div class="row"><div class="row-in"><span class="stamp">'+name(i)+'</span><output id="time'+i+'">0.0 s</output></div>'+
    '<div class="row-in"><button class="play" id="play'+i+'"></button><button class="skip" id="second'+i+'">'+pick('只聽後段','Play second part')+'</button></div></div>'+wave(v,i)+
    '<div class="subtitles"><span>'+pick('相同的前段','Identical opening')+'</span><span>'+pick('換掉的聲音','Different source')+'</span></div></article>').join(''));
  e.evidence.forEach((rec,i)=>{
    const a=players[i];
    a.onplay=a.onpause=a.onended=()=>togglePlay(i);
    a.ontimeupdate=()=>clock(i);
    $('play'+i).onclick=()=>play(i,false);
    $('second'+i).onclick=()=>play(i,true);
    $('seek'+i).oninput=event=>{a.currentTime=Number(event.target.value);clock(i)};
    clock(i);togglePlay(i);
  });
}
function buttons(id,strings,mark,fn){
  html(id,strings.map((t,i)=>'<button aria-pressed="'+String(i===mark)+'" data-num="'+i+'">'+t+'</button>').join(''));
  [...$(id).querySelectorAll('button')].forEach((b,i)=>b.onclick=()=>fn(i));
}
function reveal(n){
  guess=n;
  $('prompt').hidden=true;$('result').hidden=false;
  renderScores();
  $('answer').scrollIntoView({block:'nearest'});
}
function mask(k,i){
  let row=current().evidence[i].records[seed][k];
  if(k==='matched'||k==='early')row=row[first];
  const [a,b]=row[order];
  return {a,b,yes:(a>=b)===(order===0)};
}
function labelsFor(k){
  return {matched:['Matched',pick('沿用第一題','Written for first prompt')],
          early:['Frame',pick('仍用第一題','First prompt again')],
          diagonal:['Matched',pick('預先知道目標題','Target known at write time')],
          frame:['Frame',pick('使用當前題','Current question')],
          adaptive:['Adaptive',pick('逐段壓縮','Per recording')]}[k];
}
function renderScores(){
  const e=current(),fixed=seed===0&&order===0,old=first===0;
  html('answer','<strong>'+pick('標註答案為錄音 ','Source label · clip ')+name(e.yes)+'</strong>'+
    '<span>'+(guess===2?'':guess===e.yes?pick('你選對了。','You picked the labelled source.'):pick('你選了 ','Your choice · ')+name(guess))+'</span>'+
    '<button id="hide">'+pick('回到聽音','Listen again')+' ↺</button>');
  $('hide').onclick=()=>{guess=null;render()};
  set('how',pick('改變第一次問的問題，錄音和目標題保持不變。','Change the first question while keeping both recordings and the target fixed.'));
  buttons('initial',e.first.map((v,i)=>esc(stem(i))),first,i=>{first=i;renderScores();$('initial').children[i].focus({preventScroll:true})});
  set('scoreTitle',e.target);
  set('sample',e.reader+' · '+pick('種子 ','Seed ')+DATA.seeds[seed]+' · '+(order?'B':'A')+' = Yes');
  const keys=page?['matched','diagonal','frame','adaptive']:['matched','early','frame'];
  const rows=keys.map((k,n)=>{
    const [title,sub]=labelsFor(k),values=[mask(k,0),mask(k,1)];
    const ok=values.every((v,i)=>v.yes===(i===e.yes));
    return '<tr data-method="'+k+'" class="'+(n===keys.length-1?'last':'')+'"><td><b>'+title+'</b><small>'+sub+'</small></td>'+
      values.map((v,i)=>'<td><span class="ans '+(v.yes===(i===e.yes)?'ok':'bad')+'">'+(v.yes?'Yes':'No')+'</span></td>').join('')+
      '<td>'+('<span class="ans '+(ok?'ok':'bad')+'">'+(ok?'✓':'×')+'</span>')+'</td><td>'+e.scores[k].toFixed(2)+'%</td></tr>';
  }).join('');
  const key=i=>name(i)+' · '+(i===e.yes?'Yes':'No');
  html('outcomes','<thead><tr>'+[pick('方法','Rule'),key(0),key(1),pick('全對','Both'),pick('整批','All')].map(t=>'<th scope="col">'+t+'</th>').join('')+'</tr></thead><tbody>'+rows+'</tbody>');
  let story=pick('種子或選項順序已切換。整批分數始終包含所有種子和兩種順序。','Changing the fit or option order changes the individual example. The cohort average always uses both orders and all fits.');
  if(fixed){
    if(page===0)story=pick('原本的寫入器在兩段都答「'+(old?'有':'沒有')+'」。試著切換上方的第一題。最後兩列使用相同的檔案、寫入器和呼叫次數。只有交給寫入器的問題不同。','The original writer yields '+(old?'Yes':'No')+' on both files. Switch the first prompt. The last two rows use identical bytes, writer and call count. Only the prompt given to the writer changes.');
    if(page===1)story=pick('原本知道題目時能分開兩段。共用的壓縮方向丟了這個判斷，依錄音選方向後又答對了。同樣的檔案預算，換成新名稱後整批仍只有約三分之一成對答對。','When given the target at write time, the old system gets this pair right. The shared transform loses the pair. A basis fitted to each recording restores it. Only about one third of pairs succeed across this new vocabulary.');
    if(page===2)story=pick('MiDashengLM 在這裡保不住原本答對的一對。看最後一欄，整批的進步並不保證每題都進步。這個讀法直接把解開的聲學特徵交給模型。','MiDashengLM loses a previously successful pair. An overall gain in the last column does not ensure success on every question. This reader passes restored acoustic features straight to the model.');
  }
  set('story',story);
  set('limits',pick('每段分開作答，兩段都正確才算成功。最後一欄為 '+e.n+' 組的成對率。'+(page?'第二列是原題基準。':'')+'這三個例子在看過結果後選出，模型回答皆為實驗紀錄。',
    'The model answers each file alone. The last column requires both correct, averaged over '+e.n+' quartets. '+(page?'Row two is the original-question reference. ':'')+'The three examples were selected after scoring. All model answers are archived.'));
  set('more',pick('更換種子或選項順序，查看原始分數','Change seed or option order and inspect scores'));
  set('fitText',pick('寫入器種子','Writer seed'));set('orderText',pick('選項','Order'));
  html('fit',DATA.seeds.map((s,j)=>'<option value="'+j+'">'+s+'</option>').join(''));$('fit').value=seed;
  html('order','<option value="0">A Yes · B No</option><option value="1">A No · B Yes</option>');$('order').value=order;
  $('fit').onchange=()=>{seed=Number($('fit').value);renderScores();$('fit').focus({preventScroll:true})};
  $('order').onchange=()=>{order=Number($('order').value);renderScores();$('order').focus({preventScroll:true})};
  html('logits',e.evidence.map((rec,i)=>'<div><strong>'+name(i)+'</strong> · '+esc(rec.labels.join(' '))+'<br><code>SHA-256 '+rec.wave+'</code><br>'+
    keys.map(k=>{const v=mask(k,i);return esc(labelsFor(k).join(' · '))+' <code>'+v.a.toFixed(4)+' / '+v.b.toFixed(4)+'</code>'}).join('<br>')+'</div>').join(''));
  set('auditText',pick('兩段波形共用刻度，圖高為每 50 毫秒均方根振幅的平方根。每列是 A / B 的原始 logits，平手選 A。Direct 不使用寫入器，答題不受該種子影響。','Both waveforms use a shared scale for the square root of 50 ms RMS amplitude. Each row gives raw A / B logits. A wins a tie. Direct uses no writer and is independent of its seed.'));
}
function render(){
  const e=current();
  document.documentElement.lang=en?'en':'zh-Hant';
  set('lang',en?'中文':'English');
  set('brand',pick('同一份記憶，換個問題','One memory, another question'));
  buttons('tabs',category().map((t,i)=>'<span>0'+(i+1)+'</span>'+t),page,loadCase);
  set('tag',title()+' · '+e.n+pick(' 組',' quartets'));
  set('target',(en?targetEn:targetZh)[page]);
  set('source',pick('這兩段錄音的前 5.25 秒完全一樣，後 5 秒換了一個聲音。','Both files start with the same 5.25 seconds. One source changes in the last five.'));
  set('reader',e.reader+' · '+e.method+' · '+e.kib+' KiB');
  tracks();
  $('result').hidden=guess===null;$('prompt').hidden=guess!==null;
  html('prompt','<div class="row"><h2>'+pick('先聽再選，或直接看結果。','Listen and choose, or show the results.')+'</h2><div class="stack">'+
       [pick('錄音 A','Clip A'),pick('錄音 B','Clip B'),pick('看模型回答','Show answers')].map((s,j)=>'<button class="'+(j===2?'quiet':'accent')+'" data-guess="'+j+'">'+s+'</button>').join('')+'</div></div>');
  [...$('prompt').querySelectorAll('button')].forEach((b,i)=>b.onclick=()=>reveal(i));
  if(guess!==null)renderScores();
  set('note',pick('本機展示用，內含六段原始混音。','Local demo with six original mixtures.'));
}
function loadCase(i){
  pauseAll();
  players.forEach(a=>{a.ontimeupdate=a.onplay=a.onpause=a.onended=null});
  page=i;seed=order=first=0;guess=null;$('audit').open=false;set('message','');
  players=current().evidence.map(e=>new Audio('data:audio/wav;base64,'+e.audio));
  render();
}
$('lang').onclick=()=>{en=!en;render()};
loadCase(0);
</script>
</body>
</html>
