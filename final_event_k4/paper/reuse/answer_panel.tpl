// Held-out short prompts. All counts are reconstructed from individual outputs.
let wordCode=0, wordFilter=0, wordItem=0, wordInitial=0;
function wordCounts(method){
  const sets=range(7).map(()=>[]);
  for(const [i,item] of local().words.items.entries()){
    const right=item.full[1],[,ok,same]=item[method];
    const type=(right?1:4)+(same?0:ok===right?1:2);
    sets[0].push(i);
    sets[type].push(i);
  }
  return sets;
}
function wordLabel(n){
  return [tx('全部題目','All items'),tx('相同且正確','Same, correct'),
    tx('不同也正確','Also correct'),tx('變成錯答','Lost'),
    tx('重複錯答','Same mistake'),tx('改答仍錯','Still wrong'),tx('改為答對','Fixed')][n];
}
function wordsPanel(){
  const {files,codes}=db.words, {items,diff,passed}=local().words;
  const titles=['Adaptive','Frame','Opus'],code=codes[wordCode];
  const sets=wordCounts(code), counts=sets.map(a=>a.length);
  if(!counts[wordFilter])wordFilter=0;
  const choices=sets[wordFilter];
  if(!choices.includes(wordItem))wordItem=choices[0];
  const index=choices.indexOf(wordItem), rank=Math.floor(wordItem/2), j=wordItem%2;
  const doc=files[rank], example=items[wordItem], other=files[doc.swap], gold=doc.refs[j];
  const full=counts[1]+counts[2]+counts[3], kept=counts[1]+counts[2],fixed=counts[6];
  const n=counts[0], total=kept+fixed, same=counts[1]+counts[4], percent=x=>(100*x/n).toFixed(2)+'%';
  const numWord=x=>(x>0?'+':'')+x.toFixed(2), interval=x=>numWord(x[0])+' ['+x.slice(1).map(t=>t.toFixed(2)).join(', ')+']';
  const fileTitle=i=>files[Math.floor(i/2)].key+' · Q'+(i%2+1);
  const pill=(t,cls)=>'<span class="'+cls+'">'+t+'</span>';
  const refresh=id=>{draw();$(id)?.focus({preventScroll:true})};
  $('subtitle').textContent=tx('同一份記憶改用短答。保留原來的回答，也可能保留原來的錯誤。','Ask for a short answer from the same file. Reproducing the original reply can also reproduce a mistake.');
  $('archive').textContent=tx('164 段錄音，328 題短答','164 recordings · 328 short questions')+' · '+local().bytes/1024+' KiB';
  put('summary',meter(tx('原音答對','Full audio correct'),percent(full),full+' / '+n)+
    meter(titles[wordCode]+tx(' 答對',' correct'),'<strong>'+percent(total)+'</strong>',
      tx('保住 ','Kept ')+kept+tx(' 題，救回 ',' + fixed ')+fixed+tx(' 題',''))+
    meter(tx('與原音輸出相同','Same answer as full audio'),percent(same),counts[1]+tx(' 個正答，',' correct · ')+counts[4]+tx(' 個錯答',' wrong')));
  const tile=idx=>'<button id="wType'+idx+'" data-count="'+counts[idx]+'" aria-pressed="'+(wordFilter===idx)+'" '+(!counts[idx]?'disabled':'')+'>'+
      '<b>'+counts[idx]+'</b><span>'+wordLabel(idx)+'</span></button>';
  function line(name,key,entry,chosen=false){
    const [text,right,unchanged,norm]=entry;
    const label=text.trim()||tx('空白回答','Empty answer');
    const help=label===norm?'':'<small>'+tx('計分形式 ','Scored as ')+esc(norm||'∅')+'</small>';
    return '<div class="wordLine'+(chosen?' primary':'')+'" data-method="'+key+'"><div>'+esc(name)+'</div><div>'+
      '<b>'+esc(label)+'</b>'+help+'</div><div>'+flag(right,tx('✓ 符合','✓ Match'),tx('× 未符合','× Miss'))+
      (key==='full'?'':'<small>'+ (unchanged?tx('與原音相同','Same as full'):tx('與原音不同','Changed'))+'</small>')+'</div></div>';
  }
  const group=(good,start,size)=>'<div class="wordSet"><div class="lead"><h3>'+
    (good?tx('原音答對','Full audio correct'):tx('原音答錯','Full audio wrong'))+'</h3><b>'+size+'</b></div>'+
    '<div class="wordStrip" aria-hidden="true">'+join(range(3),x=>'<span style="width:'+counts[start+x]*100/size+'%"></span>')+'</div>'+
    '<div class="wordChoices">'+join(range(3),x=>tile(start+x))+'</div></div>';
  const comp=diff['adaptive-opus'];
  const sameLabel=tx('正規化後的輸出相同','Identical normalized answers');
  const swapKey=code==='frame'?'swap_frame':'swap_adaptive';
  put('work','<div class="panel" id="wordKinds"><div class="lead"><h2>'+tx('哪幾題保住了？','Which answers survive?')+'</h2>'+
    '<div class="wordButtons" id="wordMethod">'+join(titles,(name,i)=>button(i,name,i===wordCode))+'</div></div>'+
    '<div class="small">'+tx('選一格看實際回答。每題只計一次。','Select a cell to inspect the answers. Each prompt counts once.')+'</div>'+
    '<div class="grid2">'+group(true,1,full)+group(false,4,n-full)+'</div>'+
    '<div class="wordSummary"><button id="wType0" aria-pressed="'+(wordFilter===0)+'">'+wordLabel(0)+' · '+n+'</button><div class="small">'+
      tx('Adaptive 相對同容量 Opus 的差距，單位為百分點。','Adaptive minus equal-sized Opus, in percentage points. ')+
      sameLabel+' '+interval(comp.exact_full)+tx('，答對率 ',' · accuracy ')+interval(comp.any)+'</div></div></div>'+
    '<div class="panel" id="adjudicate"><button id="tieToggle" aria-controls="tieBody" aria-expanded="'+tieOpen+'">'+(tieOpen?'−':'+')+' '+
    tx('標註分歧會改變結論嗎？','Does retention survive a different answer key?')+'</button><div id="tieBody" '+(tieOpen?'':'hidden')+'></div></div>'+
    '<div class="panel" id="wordPrompt"><div class="lead"><h2>'+wordLabel(wordFilter)+' · '+(index+1)+' / '+choices.length+'</h2>'+
    '<div class="wordButtons"><button id="wordBack">‹ '+tx('上一題','Previous')+'</button><button id="wordForward">'+tx('下一題','Next')+' ›</button></div></div>'+
    '<div class="controls wordFields">'+control('wordChoice',tx('錄音與問題','File and prompt'),choices.map(fileTitle),index)+
    control('wordSeed',tx('Matched 種子','Matched seed'),db.seeds,seed)+
    control('wordFirst',tx('Matched 寫入題','Matched initial question'),doc.stems,wordInitial,'double')+'</div>'+
    '<div class="explain"><div class="small">'+esc(doc.key)+' · '+doc.seconds.toFixed(1)+' s · '+(doc.key[0]==='f'?tx('80 段混合提問','80 mixed recordings'):tx('另 84 段錄音','84 additional recordings'))+'</div>'+
    '<h3 id="wordStem">'+esc(doc.prompts[j])+'</h3><div class="small">'+tx('三份人工答案　','Three human answers · ')+join(gold,t=>tag(esc(t))+' ')+'</div></div>'+
    '<div class="small note">'+tx('Matched 的寫入問題　','Matched initial prompt · ')+esc(doc.stems[wordInitial])+'</div>'+
    '<div class="wordTable">'+line(tx('原音','Full audio'),'full',example.full)+
    join(codes,(key,k)=>line(titles[k],key,example[key],key===code))+
    line('Matched','matched',example.matched[4*seed+wordInitial])+
    line(tx('純文字','Text only'),'text',example.text)+
    line(tx('交換檔案','Swap')+' · '+(swapKey==='swap_frame'?'Frame':'Adaptive')+' · '+other.key,swapKey,example[swapKey])+'</div>'+
    '<div class="stack"><button id="wordPlay">▷ '+tx('聽原錄音','Play original')+' · '+doc.key+'</button><button id="wordSwap">▷ '+
    tx('聽交換錄音','Play exchanged file')+' · '+other.key+'</button>'+
    (doc.key[0]==='f'?'<button id="wordTriple">'+tx('這一題加兩題是非題','Add two binary questions')+' →</button>':'')+'</div>'+
    '<p class="note small">'+tx('完整回答經正規化後符合任一個參考答案就算答對。可改變 Matched 的種子和寫入題，上面的統計不受影響。音訊只在有原始快取的本機提供。','The whole normalized answer must match at least one reference. Changing the Matched writer or initial question leaves the totals unchanged. Playback requires the original local cache.')+'</p></div>');
  put('notes','<div class="panel"><div class="lead"><h2>'+tx('事先指定的 Adaptive 測試','Prespecified Adaptive comparison')+'</h2>'+
    flag(passed,tx('四項都通過','Four checks passed'),tx('未通過','Failed'))+'</div>'+
    '<p class="small">'+tx('下列數字固定用 Adaptive，和上面選哪一格無關。正確率須優於前三個對照，與原音相比下界至少 −5 點。','These results always use Adaptive. Accuracy must beat the first three controls and retain a lower limit of at least −5 points against full audio.')+'</p>'+
    '<div class="wordDiff">'+join(['matched','text','swap_adaptive','full'],(key,i)=>'<div><b>'+['Matched',tx('純文字','Text only'),tx('交換檔案','Swapped'),tx('原音','Full audio')][i]+'</b> '+interval(diff['adaptive-'+key].any)+'</div>')+'</div></div>');
  put('foot','<div>'+tx('Clotho-AQA 訓練清單只用於評估。區間按 82 對錄音重抽 20,000 次。六格拆解是事後分析。','Clotho-AQA training list used only for evaluation. Intervals resample 82 file pairs 20,000 times. The six-cell breakdown is retrospective.')+'</div><code>'+esc(db.words.plan)+'</code>');
  if(tieOpen)keyPanel();
  $('tieToggle').onclick=()=>{
    tieOpen=!tieOpen;
    if(tieOpen)tieAt=wordItem;
    refresh('tieToggle');
    if(tieOpen)$('adjudicate').scrollIntoView({block:'start'});
  };
  setList('wordMethod',key=>{wordCode=+key;draw();document.querySelector('#wordMethod [aria-pressed=true]').focus({preventScroll:true})});
  for(let i=0;i<7;i++)$('wType'+i).onclick=()=>{wordFilter=i;wordItem=sets[i][0];refresh('wType'+i)};
  for(const [key,fn] of Object.entries({wordChoice:v=>wordItem=choices[v],wordFirst:v=>wordInitial=v,wordSeed:v=>seed=v})){
    $(key).onchange=e=>{fn(+e.target.value);refresh(key)};
  }
  const move=(delta,id)=>{wordItem=choices[(index+delta+choices.length)%choices.length];refresh(id)};
  $('wordBack').onclick=()=>move(-1,'wordBack');
  $('wordForward').onclick=()=>move(1,'wordForward');
  $('wordPlay').onclick=()=>humanSound(rank,files);
  $('wordSwap').onclick=()=>humanSound(doc.swap,files);
  if($('wordTriple'))$('wordTriple').onclick=()=>{
    fetchCohort=fetchSets().indexOf('human');fetchKind=0;cacheOpen=false;
    fetchIndex=fetchCases().bins[0].findIndex(v=>db.field[v.g].key===doc.key);
    mixedPrompt=j;mixedOther=0;mixedRead=1;view='suffix';draw();
    $('sameRecord').scrollIntoView({block:'start'});
  };
}


// Resolve each three-way tie once and reuse the choice across all 20,000 draws.
let tieOpen=false, tieKey='', tieAt=-1, tieWeights=null;
function tieScores(key){
  const t=db.words.ties, items=local().words.items;
  if(!tieWeights)tieWeights=Uint8Array.from(atob(t.packed),x=>x.charCodeAt(0));
  const selected=t.fixed.slice(), sums=new Int16Array(t.columns);
  t.ids.forEach((id,k)=>{selected[id]=+key[k]});
  let hits=0,original=0;
  for(const [i,k] of selected.entries()){
    const item=items[i], label=t.labels[i][k];
    const a=Number(label===item.adaptive[3]), b=Number(label===item.full[3]);
    hits+=a; original+=b;
    if(t.group[i]!==-1)sums[t.group[i]]+=a-b;
  }
  const n=items.length, hist=new Uint32Array(2*n+1);
  let p=0;
  for(let r=0;r<t.draws;r++){
    let s=0;
    for(let i=0;i<t.columns;i++,p++){
      const weight=(tieWeights[p>>1]>>((p&1)*4))&15;
      s+=weight*sums[i];
    }
    hist[n+s]++;
  }
  function at(k){
    let total=0;
    for(let i=0;i<hist.length;i++)if((total+=hist[i])>k)return i-n;
    throw Error('Resampling count mismatch');
  }
  const lower=(at(499)+39*at(500))/40, upper=(39*at(19499)+at(19500))/40;
  return {hits,original,stats:[hits-original,lower,upper].map(v=>v*100/n)};
}
function keyPanel(){
  const t=db.words.ties, panel=local().words.ties;
  if(!tieKey)tieKey=panel.minimum.key;
  if(!t.ids.includes(tieAt))tieAt=t.ids.includes(wordItem)?wordItem:panel.live[0];
  const which=t.ids.indexOf(tieAt), doc=db.words.files[Math.floor(tieAt/2)], j=tieAt%2;
  const r=local().words.items[tieAt];
  const current=tieScores(tieKey), [mean,lo,hi]=current.stats;
  const val=x=>(x>0?'+':'')+x.toFixed(2);
  const extent=Math.ceil(Math.max(7,Math.abs(panel.minimum.stats[1]),Math.abs(panel.maximum.stats[2])))+1;
  const pos=x=>50+50*x/extent;
  const marks=[-5,0].map(x=>'<span class="keyTick" style="left:'+pos(x)+'%">'+x+'</span>').join('');
  const referenceButton=(raw,k)=>{
    const match=t.labels[tieAt][k], full=r.full[3]===match, adaptive=r.adaptive[3]===match;
    return '<button id="tieVote'+k+'" aria-pressed="'+(+tieKey[which]===k)+'"><b>'+esc(raw)+'</b><small>'+
      (full&&adaptive?tx('都得分','Both'):full?tx('原音得分','Full only'):adaptive?tx('Adaptive 得分','Adaptive only'):tx('都不得分','Neither'))+'</small></button>';
  };
  const exampleTitle=x=>filesKey(x)+' · '+db.words.files[Math.floor(x/2)].prompts[x%2];
  function filesKey(x){return db.words.files[Math.floor(x/2)].key+' / '+(x%2+1)}
  const position=panel.live.indexOf(tieAt);
  const label=position===-1?tx('不改變差距','No effect on gap'):(position+1)+' / '+panel.live.length;
  const html='<div class="lead"><h3>'+tx('三個人，三個答案','Three people, three answers')+'</h3>'+
    flag(lo>=-5,tx('守住五點','Within five points'),tx('下界低於 −5','Lower limit below −5'))+'</div>'+
    '<p>'+tx('有多數就採多數。剩下 119 題每題只能選一個答案，所有方法共用。改變其中 ','Keep every majority answer. Resolve each of the other 119 prompts once for all methods. Only ')+
    panel.live.length+tx(' 題的選擇會影響這個模型相對原音的差距。',' ties can affect this model’s gap from full audio.')+'</p>'+
    '<div class="wordButtons"><button id="tieLow">'+tx('最不利的選法','Worst for Adaptive')+'</button>'+
    '<button id="tieHigh">'+tx('最有利的選法','Best for Adaptive')+'</button>'+
    '<button id="tieNext">'+tx('下一個有影響的問題','Next consequential tie')+' ›</button></div>'+
    '<div id="tieResult" role="status"><div class="small">'+tx('Adaptive 相對原音，百分點','Adaptive minus full audio, pp')+'</div><b>'+
    val(mean)+' ['+val(lo)+', '+val(hi)+']</b><span>Adaptive '+current.hits+' / 328 &nbsp; · &nbsp; '+
    tx('原音 ','Full ')+current.original+' / 328</span></div>'+
    '<div class="keyScale" aria-hidden="true">'+marks+
    '<div class="keyCI" style="left:'+pos(lo)+'%;width:'+(pos(hi)-pos(lo))+'%"></div>'+
    '<div class="keyDot" style="left:'+pos(mean)+'%"></div></div>'+
    '<div class="controls tieChoose">'+control('tieQuestion',tx('119 道分歧題','119 tied prompts')+' · '+(position<0?label:tx('有影響的第 ','With effect ')+label),t.ids.map(exampleTitle),which)+'</div>'+
    '<h3 id="tieStem">'+esc(doc.prompts[j])+'</h3><p class="small">'+tx('原音 ','Full ')+tag(esc(r.full[0].trim()||'∅'))+
    ' &nbsp; Adaptive '+tag(esc(r.adaptive[0].trim()||'∅'))+'</p>'+
    '<div class="wordChoices">'+join(doc.refs[j],referenceButton)+'</div>'+
    '<p class="small">'+tx('每次選擇都用同一組 20,000 次錄音配對重抽，重算 95% 區間。只檢查相對原音的準確率。正式成績仍按任一參考答案計分。','Choose one answer to recompute the 95% interval with the same 20,000 draws of recording pairs. This sensitivity check covers retention alone. The original score still accepts any reference.')+'</p>'+
    '<button id="tieInspect">'+tx('查看這一題的所有輸出','Inspect this prompt')+' ↓</button>';
  put('tieBody',html);
  const repaint=id=>{keyPanel();remember();$(id)?.focus({preventScroll:true})};
  $('tieLow').onclick=()=>{tieKey=panel.minimum.key;repaint('tieLow')};
  $('tieHigh').onclick=()=>{tieKey=panel.maximum.key;repaint('tieHigh')};
  $('tieNext').onclick=()=>{tieAt=panel.live[(position+1)%panel.live.length];repaint('tieNext')};
  $('tieQuestion').onchange=e=>{tieAt=t.ids[+e.target.value];repaint('tieQuestion')};
  for(let k=0;k<3;k++)$('tieVote'+k).onclick=()=>{
    tieKey=tieKey.slice(0,which)+k+tieKey.slice(which+1);repaint('tieVote'+k);
  };
  $('tieInspect').onclick=()=>{
    wordItem=tieAt;wordFilter=wordCode=0;draw();$('wordPrompt').scrollIntoView({block:'start'});
  };
}
