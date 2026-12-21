<!doctype html>
<html lang="zh-Hant" data-view="script">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>When to Bind a Question to Audio Memory · Five-minute poster session</title>
<style>
:root{--ink:#102642;--teal:#00685d;--blue:#31588c;--faint:#e7f4f0;--gray:#496177;--edge:#cfdae3;--line:#dce6ed;--paper:#fff;--spot:#ffbd85;--bar:0%;--scroll:145px}
*{box-sizing:border-box}
html{scroll-padding-top:var(--scroll)}
html[lang=en] [lang=zh-Hant],html[lang=zh-Hant] [lang=en],
html:not([data-view=qa]) .qa,[data-view=qa] .speech,[data-view=card] .lines,[data-view=script] .cue,
html:not([data-view=card]) .notes,[data-view=qa] .follow{display:none}
body{margin:0;background:#f1f5f6;color:var(--ink);font:17px/1.64 "Lato","Noto Sans TC","PingFang TC","Microsoft JhengHei",sans-serif;-webkit-text-size-adjust:100%}
a{color:var(--teal);text-decoration-thickness:1px;text-underline-offset:.18em}
button,input{font:inherit;cursor:pointer}
button{line-height:1.22;background:var(--paper);color:var(--ink);border:1px solid var(--edge);border-radius:6px;min-height:40px;padding:.44em .85em;font-weight:700}
button:focus-visible,a:focus-visible,summary:focus-visible,input:focus-visible{outline:3px solid #dc761c;outline-offset:3px}
button:hover{color:var(--teal);background:var(--faint)}
h1,h2,h3,p{margin:0}
main{max-width:1020px;background:white;margin:22px auto 40px;box-shadow:0 5px 26px #0b22400c;border-top:6px solid var(--teal)}
header,article,footer,.display,nav{padding-inline:clamp(18px,5vw,60px)}
header{padding-top:22px;padding-bottom:22px}
.eyebrow,.actions,.navlinks,.tabs,.display,.timer,.timerbox,.chapterTitle,.facts,.quicklinks,footer,.indices{display:flex;align-items:center}
.eyebrow,footer{justify-content:space-between;gap:10px;flex-wrap:wrap}
.brand{color:var(--teal);font-size:.92rem;letter-spacing:.016em;font-weight:900;display:flex;align-items:center;gap:10px}
.mark{height:30px;width:40px;flex:none;fill:none;stroke:currentColor;stroke-width:3;stroke-linecap:round}
.actions,.tabs,.timer,.timerbox{gap:8px}
.actions button{font-size:15px;min-height:36px}
h1{font-weight:900;font-size:clamp(1.55rem,3.2vw,2.55rem);line-height:1.22;letter-spacing:-.024em;margin:.6em 0 .24em}
.heading p{font-size:1rem;color:var(--gray)}
nav{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;padding-top:1px;padding-bottom:17px}
.tabs button{background:#f1f5f7;color:var(--gray);border-color:transparent;font-size:16px}
.tabs button[aria-pressed=true]{background:var(--ink);color:white}
.navlinks,.quicklinks{flex-wrap:wrap;gap:5px 17px;font-size:.95rem;font-weight:bold}
.clock{position:sticky;top:0;background:#0b2240;color:white;z-index:10}
.display{justify-content:space-between;gap:10px;padding-block:15px}
.timer{gap:16px}
#remaining{font-size:2rem;line-height:1.08;font-weight:900;letter-spacing:.015em;font-variant-numeric:tabular-nums;white-space:nowrap}
#phase{color:#93f2d8;font-weight:700;font-size:1rem;line-height:1.28}
#elapsed{color:#c3d4e3;font-size:.85rem;font-variant-numeric:tabular-nums}
.timerbox button{color:#fff;background:transparent;border-color:#8294ab;white-space:nowrap;min-height:42px}
#go{background:#86efd3;color:#0b2240;border-color:#86efd3;min-width:95px}
.timerbox button:hover{background:#284463}
#go:hover{background:#bcf7e7}
.follow{user-select:none;font-size:.9rem;color:#dbe7ee;margin-right:6px;display:flex;align-items:center;gap:6px}
input{width:17px;height:17px;accent-color:#23b091}
.track{height:5px;position:relative;background:#38536e}
.track::before{content:"";position:absolute;inset:0 auto 0 0;width:var(--bar);background:#67efce}
.track i{position:absolute;display:block;top:0;height:100%;width:2px;background:#0b2240}
body.ending #remaining,body.ending #phase{color:#ffc899}
body.ending .track::before{background:var(--spot)}
article{padding-top:4px}
section.beat{display:grid;grid-template-columns:110px minmax(0,1fr);column-gap:22px;padding:25px 0 24px;border-bottom:1px solid var(--edge);position:relative}
section.beat.live:before{content:"";display:block;position:absolute;left:-17px;width:5px;top:26px;bottom:26px;background:var(--teal)}
time{font-size:1.16rem;font-weight:900;color:var(--teal);line-height:1.4;display:block;font-variant-numeric:tabular-nums}
.loc{font-size:.9rem;color:var(--gray);white-space:nowrap}
.chapterTitle{flex-wrap:wrap;gap:4px 13px;justify-content:space-between}
h2{font-weight:900;line-height:1.38;font-size:1.23em}
.point{color:var(--blue);font-weight:600;line-height:1.52;font-size:.94rem;margin:.26em 0 .53em}
.point::before{content:"↗";margin-right:.38em;font-weight:bold}
.lines p+p,.cue p+p{margin-top:.55em}
.lines{font-size:1.1rem;line-height:1.78}
[lang=en] .lines{line-height:1.6}
.lines b{color:var(--teal);font-weight:800}
.cue{font-size:1.22rem;line-height:1.55;text-wrap:balance}
[data-view=card] section.beat{padding-block:18px}
aside{padding:20px 24px;background:var(--faint);margin:23px 0 16px}
h3{line-height:1.4;font-size:1.04rem;font-weight:900;color:var(--teal);margin-bottom:.4em}
.notes p+p{margin:.5em 0 0}
.facts{gap:5px 22px;flex-wrap:wrap}
.facts b{font-variant-numeric:tabular-nums}
.wrapup{font-size:1rem;color:var(--gray);padding-block:18px}
.qa{padding-top:10px}
.qa section{padding-block:18px;border-bottom:1px solid var(--edge)}
.qa h2{font-size:1.12rem;color:var(--teal);margin-bottom:.34em}
.qa p{font-size:1.03rem}
.qa section:first-child{background:var(--faint);padding-inline:18px}
.links{padding-top:24px;padding-bottom:18px}
.links p{font-size:.96rem;color:var(--gray);margin-bottom:.45em}
footer{border-top:1px solid var(--edge);padding-block:18px 25px;color:var(--gray);font-size:.85rem}
.printhead{display:none}
@media(max-width:780px){
 main{margin:0 auto;box-shadow:none}.display{padding-block:12px}
 h1{margin-top:17px}.timer{gap:12px}nav{gap:13px}
 section.beat{grid-template-columns:85px minmax(0,1fr);column-gap:12px}
 .follow{margin:0}#phase{font-size:.9rem}
}
@media(max-width:650px){
 header{padding-block:15px}.brand{font-size:.81rem;gap:6px}.actions{gap:6px}
 .mark{width:27px;height:25px}.actions button{padding-inline:.6em;min-height:34px;font-size:.87rem}
 .heading p,.navlinks,.tabs button{font-size:.92rem}
 .display{flex-wrap:wrap;gap:8px;padding-block:10px}
 .timer{justify-content:space-between;width:100%}.timerbox{width:100%;justify-content:flex-end}
 .timerText{text-align:right;min-width:0}.follow{margin-right:auto;font-size:.84rem}
 #remaining{font-size:1.7rem}#elapsed{font-size:.76rem}
 .timerbox button{padding:.35em .8em;min-height:36px;font-size:.94rem}#go{min-width:78px}
 section.beat{display:block;padding-block:21px}
 .where{display:flex;align-items:baseline;gap:10px;margin-bottom:6px}time{font-size:1.03rem}
 section.beat.live:before{left:-12px;width:4px;top:20px;bottom:20px}
 h2{font-size:1.13em}.lines{font-size:1.02rem}
 .cue{font-size:1.12rem}aside{padding:17px 15px}
 .tabs{width:100%}.tabs button{flex:1;padding-inline:6px}
}
@media(max-width:410px){.brand{font-size:.77rem}.actions{margin-left:auto}.display{padding-inline:14px}.tabs{gap:4px}}
@page{size:A4;margin:12mm 14mm 11mm}
@media print{
 :root{--ink:#102642;--teal:#00685d}
 *{print-color-adjust:exact;-webkit-print-color-adjust:exact}
 body{background:#fff;font-size:11.4pt;line-height:1.4}
 main{max-width:none;box-shadow:none;margin:0;border-top:3pt solid var(--teal)}
 header,article,footer{padding:0}header{padding-block:7pt 3pt}
 .actions,nav,.clock,.heading,.links,section.beat.live:before{display:none}
 .brand,.printhead{font-size:9.6pt}.printhead{color:var(--gray);display:block}
 .mark{width:24pt;height:16pt}.brand{gap:6pt}
 h1{font-size:19pt;margin:5pt 0 2pt;line-height:1.23}
 .printhead p{font-size:10pt}
 article{padding-top:2pt}
 section.beat,[data-view=card] section.beat{grid-template-columns:59pt 1fr;column-gap:9pt;padding-block:9pt;break-inside:avoid}
 time{font-size:12pt}.loc{font-size:9.8pt}
 h2{font-size:12.3pt;line-height:1.2}
 .point{font-size:10pt;margin:1.7pt 0 2.6pt;line-height:1.28}
 .lines{font-size:11.5pt;line-height:1.47}
 .lines p+p{margin-top:2.3pt}
 [lang=en] .lines{font-size:11.1pt;line-height:1.26}
 html[lang=en] section.beat{padding-block:7.4pt}
 .cue{font-size:12pt;line-height:1.42}.notes{margin:10pt 0 0;padding:9pt 12pt}
 .notes h3{font-size:11pt}.notes p{font-size:10.5pt;line-height:1.37;text-wrap:balance}.notes p+p{margin-top:3pt}
 .wrapup,footer{font-size:9.6pt;padding-block:6pt}
 .qa{padding-top:2pt}.qa section,.qa section:first-child{padding:7pt 0;break-inside:avoid;background:none}
 .qa h2{font-size:11.9pt;margin-bottom:2pt;line-height:1.2}.qa p{font-size:10.9pt;line-height:1.38}
 [data-view=qa] .printhead p{display:none}
 [data-view=script] section.beat{display:block;padding-block:7pt}
 [data-view=script] .where{display:flex;align-items:baseline;gap:7pt;min-width:77pt;float:left}
 [data-view=script] time{line-height:1.3;font-size:11.9pt}
 [data-view=script] h2{display:inline-block;margin-right:9pt;font-size:12.3pt}
 [data-view=script] .point{display:inline-block;margin:0 0 1pt}
 [data-view=script] .lines{clear:both;margin-top:3pt;line-height:1.38;font-size:11.4pt}
 [data-view=script] .lines p{display:inline;margin:0}
 html[lang=en][data-view=script] .lines{font-size:11.2pt;line-height:1.27}
 html[lang=en][data-view=script] h2{font-size:11.8pt}
 html[lang=en][data-view=script] .point{font-size:9.5pt}
 [data-view=card] .cue{font-size:13.3pt}
 [data-view=card] section.beat{padding-block:10.9pt}
 .printhead h1{color:var(--ink)}
 [data-view=qa] .printhead h1{font-size:17.8pt}
 html[lang=en] .qa p{font-size:10.6pt;line-height:1.28}
}
</style>
</head>
<body>
<main>
<header>
  <div class="eyebrow">
    <div class="brand"><svg class="mark" viewBox="0 0 40 30" aria-hidden="true"><path d="M2 12v6 M8 7v16 M14 3v24 M20 11v8 M26 6v18 M32 10v10 M38 13v4"/></svg>Multimodal AI Final Project</div>
    <div class="actions"><button id="print"><span lang="zh-Hant">列印</span><span lang="en">Print</span></button><button id="switch">English</button></div>
  </div>
  <div class="heading">
    <h1><span lang="zh-Hant">先問笑聲，還記得敲門嗎？</span><span lang="en">Can audio memory answer a new question?</span></h1>
    <p><span lang="zh-Hant">全組 5 分鐘。目標 4:40 講完，保留 20 秒。藍字是指圖動作，不用念。</span><span lang="en">Five minutes per group. Aim to finish at 4:40 with 20 seconds to spare. Blue text is a stage direction.</span></p>
  </div>
  <div class="printhead">
    <h1 id="printtitle"></h1>
    <p><span lang="zh-Hant">全組共 5 分鐘。依海報編號由上往下，藍字只指圖，不用念。</span><span lang="en">Five minutes for the whole group. Follow the poster from top to bottom. Skip the blue stage directions.</span></p>
  </div>
</header>
<nav aria-label="Poster session">
  <div class="tabs">
    <button data-mode="script" aria-pressed="true"><span lang="zh-Hant">逐字稿</span><span lang="en">Full talk</span></button>
    <button data-mode="card" aria-pressed="false"><span lang="zh-Hant">提示卡</span><span lang="en">Cue card</span></button>
    <button data-mode="qa" aria-pressed="false"><span lang="zh-Hant">現場問答</span><span lang="en">Q&amp;A</span></button>
  </div>
  <div class="navlinks">
    <a href="poster.pdf" target="_blank" rel="noopener"><span lang="zh-Hant">A0 海報</span><span lang="en">Poster</span></a>
    <a href="report.pdf" target="_blank" rel="noopener"><span lang="zh-Hant">論文</span><span lang="en">Paper</span></a>
    <a href="four.html" target="_blank" rel="noopener"><span lang="zh-Hant">逐題檢視</span><span lang="en">Explorer</span></a>
  </div>
</nav>
<div class="clock">
  <div class="display">
    <div class="timer">
      <div id="remaining" role="timer" aria-label="Time remaining">5:00</div>
      <div class="timerText"><div id="phase" aria-live="polite">準備好再開始</div><div id="elapsed">已用 0:00</div></div>
    </div>
    <div class="timerbox">
      <label class="follow"><input id="follow" type="checkbox"><span lang="zh-Hant">自動跟稿</span><span lang="en">Auto-scroll</span></label>
      <button id="go">開始</button><button id="reset"><span lang="zh-Hant">歸零</span><span lang="en">Reset</span></button>
    </div>
  </div>
  <div class="track" aria-hidden="true"><i style="left:15.000%"></i><i style="left:33.333%"></i><i style="left:56.667%"></i><i style="left:71.667%"></i><i style="left:87.333%"></i><i style="left:93.333%"></i></div>
</div>
<article lang="zh-Hant">
  <div class="speech">
    <section class="beat" data-start="0">
      <div class="where"><time>0:00</time><span class="loc">海報 01</span></div>
      <div>
        <h2>哪一段有敲門聲？</h2>
        <p class="point">指左上 A、B，停兩秒。</p>
        <div class="lines">
          <p>先看左上角這兩段聲音的波形。A 跟 B，哪一段有敲門聲？</p>
          <p>開頭是同一段笑聲。接著 A 有四下敲門，B 只有一聲拍手。所以問「有人敲門嗎」，應該答 A 有、B 沒有。<b>兩段都答對，這一對才得分。</b></p>
          <p>想像你有一個語音助理，錄音只能聽一次。你先問有沒有人在笑，過了一會兒才想問敲門。要是它照著第一題整理記憶，還能回答第二題嗎？</p>
        </div>
        <p class="cue">笑聲相同。A 四下敲門，B 一聲拍手。A 有、B 沒有才得分。</p>
      </div>
    </section>
    <section class="beat" data-start="45">
      <div class="where"><time>0:45</time><span class="loc">海報 01</span></div>
      <div>
        <h2>只換寫入時看到的問題</h2>
        <p class="point">指右上，先指前兩列，再移到第三列。</p>
        <div class="lines">
          <p>右邊是我們看完結果後挑的例子。把聲音壓成四個向量的模組，我們叫它寫入器。這裡的寫入器叫 Cued，存聲音的時候可以看一個問題。</p>
          <p>三列用同一個 Cued，最後都問有沒有敲門。第一列，存的時候問笑聲，Qwen 說兩段都沒有敲門，漏掉了 A。第二列，改問呼吸。兩段都有笑聲，都沒有呼吸聲的標籤。所以<b>首題正解翻過來了，追問卻還是答兩個沒有。</b></p>
          <p>到第三列，寫入時直接問敲門，Qwen 才答對這一對。</p>
        </div>
        <p class="cue">最後都問敲門。笑聲題、呼吸題的正解相反，Qwen 兩次都說兩段沒有敲門。第三列才答對。</p>
      </div>
    </section>
    <section class="beat" data-start="100">
      <div class="where"><time>1:40</time><span class="loc">海報 02</span></div>
      <div>
        <h2>把訓練的影響和提示的影響拆開</h2>
        <p class="point">先指左邊的箭頭，再指右邊的區間。</p>
        <div class="lines">
          <p>追問會跟著首題的正解走嗎？左邊用語言模型當寫入器。訓練題的標籤都保持正確，只換每題讀到的記憶。如果配成一組的兩題正解總是相同，追問就傾向跟著首題正解走。如果總是相反，兩個模型的方向分數都從正變負。</p>
          <p>可是，光看方向，解釋不了剛才漏掉的敲門聲。右邊回到同一個 Cued，只換寫入時的問題。我們特別看換了首題以後，A 的回答沒變、B 的回答也沒變的情況。讓它直接看追問，能救回多少？</p>
          <p>在四十八組新錄音裡，救回來的扣掉反而答錯的，換算成<b>每一百次測試</b>，光是這一類，Qwen 就淨多答對將近十九對。MiDashengLM 約一點二對，區間跨過零。</p>
        </div>
        <p class="cue">換訓練配對，方向翻轉。換兩個首題，A、B 各自的回答沒變。讓 Cued 改看追問後，光這類案例就讓 Qwen 每百次淨多答對約 19 對。</p>
      </div>
    </section>
    <section class="beat" data-start="170">
      <div class="where"><time>2:50</time><span class="loc">海報 03</span></div>
      <div>
        <h2>不知道下一題時要怎麼存？</h2>
        <p class="point">沿淺綠色流程從左向右指。</p>
        <div class="lines">
          <p>問題是，要等到追問出現才整理聲音，就得一直留著整段聲音的特徵。能不能一開始就只存四個向量？</p>
          <p>沿著綠色這條路徑看。這個方法叫 <b>Fixed</b>。它在任何問題出現前，用四組學到的權重，分別對聲音特徵做加權平均，存成四個向量。之後每題都用同一份記憶。模型只看到這四個向量和當前問題，拿不到上次的答案，也不用重聽。</p>
        </div>
        <p class="cue">等追問要留整串特徵。Fixed 先存四個向量，每題重用。</p>
      </div>
    </section>
    <section class="beat" data-start="215">
      <div class="where"><time>3:35</time><span class="loc">海報 04</span></div>
      <div>
        <h2>哪一種寫法更能應付追問？</h2>
        <p class="point">先指灰色，再比較藍綠兩列。</p>
        <div class="lines">
          <p>還是這四十八組，這次每種方法各看五次訓練。訓練題數相同，每次只讀四個向量。灰色是語言模型照著首題寫，訓練配方用開發集從七種裡面挑。</p>
          <p>請看藍色和綠色，這是事後補的比較。Cued 跟 Fixed 讀法一樣，寫入時只有 Cued 先看首題。從藍色換成綠色，Qwen 的成對正確率從三成左右升到七成二。MiDashengLM 從六成五升到七成三。<b>兩個模型都有進步，幅度差很多。</b></p>
        </div>
        <p class="cue">灰色從七種配方選出。藍綠是事後比較。Qwen 約 30% 到 72%，MiDashengLM 約 65% 到 73%。</p>
      </div>
    </section>
    <section class="beat" data-start="262">
      <div class="where"><time>4:22</time><span class="loc">海報 04</span></div>
      <div>
        <h2>回到那四下敲門</h2>
        <p class="point">指最下方，再回到 A 的四下敲門。</p>
        <div class="lines">
          <p>跟只練原題的版本比，還不能排除 Qwen 原題退步超過五個百分點。<b>從笑聲換到敲門，先存聲音、再看問題，讓兩個模型都答對了更多追問。</b></p>
        </div>
        <p class="cue">跟只練原題的版本比，Qwen 原題可能掉超過五點。先存聲音，兩個模型都答對更多追問。</p>
      </div>
    </section>
    <aside class="notes">
      <h3>時間不夠就從這裡收尾</h3>
      <p>先問笑聲，模型可能漏掉敲門。在測試中，先存四個向量再問，兩個模型都答對更多追問。</p>
      <p>多人分段可在 1:40 或 2:50 交棒。時間是全組共用，換人時讓計時繼續。</p>
    </aside>
    <div class="wrapup"><b>4:40 – 5:00</b>　留給停頓或提問，也可以提早結束。主講不需要播放音訊或開啟展示頁。</div>
  </div>
  <div class="qa">
    <section><h2>只有二十秒，怎麼說？</h2>
      <p>先問笑聲，再問敲門，模型可能就漏掉了。即使把首題改成呼吸聲，它還是漏掉同一聲敲門。先存四個向量再問，兩個模型都答對了更多追問。</p></section>
    <section><h2>跟一般音訊壓縮比，新意在哪裡？</h2>
      <p>我們能只改訓練配對，把追問對首題正解的依賴方向反過來。再以正解相反的兩個首題，量出方向分數沒捕捉到的錯誤，並證明只剩彙總成績時，還需記哪個失敗次數。四向量提供可測試的解法。</p></section>
    <section><h2>首題答案有送回模型嗎？方向分數又是什麼？</h2>
      <p>沒有。兩次讀取互不傳答案。把兩個首題與兩個追問交叉，四格全跟首題正解走的比例，減掉全反向的比例，再乘一百。分數可以是負值。反向訓練時，Qwen 和 MiDashengLM 的追問仍有 @@q_same@@% 和 @@d_same@@% 跟自己的首題預測相同。</p></section>
    <section><h2>為什麼同答貢獻不是那一小群的正確率？</h2>
      <p>為了知道這些案例占整體進步多少，分母用全部試次。48 組、六次訓練，Cued 改看當前題，Qwen 和 MiDashengLM 總增益為 @@q_gain@@ 和 @@d_gain@@ 個百分點，同答部分為 @@q_inv@@ 和 @@d_inv@@ 點。只有 Qwen 的同答貢獻區間完全大於零，這個差別會隨寫入器而變。</p></section>
    <section><h2>定理多記的那個數是什麼？</h2>
      <p>記 d，也就是兩個首題同答而且整對沒答對的次數占全部試次的比例。M 是寫入時就看見當前題的成對正確率。如果 d 大於 1 − M，就算把所有當前錯誤都算在同答部分，救回來的仍較多。這是樣本界限，實驗的統計區間要另外估。</p></section>
    <section><h2>第三列已經答對了，為什麼還要 Fixed？</h2>
      <p>第三列要等追問來了才整理整串聲音特徵。Fixed 先學好加權方式，每段只留四個 BF16 向量。Qwen 每個向量有 4,096 維，共 32 KiB。MiDashengLM 為 3,584 維，共 28 KiB。後續只讀這些向量和當前題。</p></section>
    <section><h2>為什麼需要灰色和藍色兩條基線？</h2>
      <p>灰色從七種換題訓練比例中，在原題退步不超過五點下選追問最高者，Qwen @@q_mix@@%、MiDashengLM @@d_mix@@%。每次訓練 1,344 段混音、10,752 題次、448 次更新。參數和算力仍不同。藍色 Cued 與 Fixed 讀法相同，事後比較的增益為 @@q_diff@@ 和 @@d_diff@@ 點。</p></section>
    <section><h2>為什麼一邊六次、一邊五次？原題呢？</h2>
      <p>同一批 48 組，第二區用六個既有 Cued 權重換提示。第四區比較各系統，排除用於選模的種子 17。Fixed 對只練原題的 Matched+，Qwen 原題差 @@q_orig@@ 點，95% 區間 [@@q_low@@, @@q_high@@]，下限低於 −5，未確立非劣性。</p></section>
    <section><h2>對自然錄音也能下相同的結論嗎？</h2>
      <p>Clotho-AQA 要求同檔兩題都答對，Lab 另用了 1,888 個人工答案。在 100 段、各十次重訓時，只有 MiDashengLM 過關。Qwen 另做三十次才通過這一批，沿用相同錄音。不能把海報的七成外推成自然對話正確率。</p></section>
  </div>
  <div class="links">
    <h3>有追問時再展示</h3>
    <p>連結會在新分頁顯示封存答案。四個檔案放在同一個資料夾，即可離線使用。論文第 3–7 頁是受控測試，第 8、17 頁是自然錄音。</p>
    <div class="quicklinks">
      <a href="four.html#knock-zh" target="_blank" rel="noopener">敲門範例</a>
      <a href="four.html#confirmation-zh" target="_blank" rel="noopener">40 組提示測試</a>
      <a href="four.html#replication-zh" target="_blank" rel="noopener">48 組提示重測</a>
      <a href="four.html#mixed-zh" target="_blank" rel="noopener">七種訓練配方</a>
      <a href="four.html#mixture-zh" target="_blank" rel="noopener">使用比例</a>
      <a href="four.html#natural-zh" target="_blank" rel="noopener">自然錄音</a>
      <a href="four.html#phone" target="_blank" rel="noopener">電話聲</a>
      <a href="four.html#cutlery" target="_blank" rel="noopener">餐具碰撞</a>
    </div>
  </div>
</article>
<article lang="en">
  <div class="speech">
    <section class="beat" data-start="0">
      <div class="where"><time>0:00</time><span class="loc">Poster 01</span></div>
      <div>
        <h2>Which clip has a knock?</h2>
        <p class="point">Point to A and B. Pause for two seconds.</p>
        <div class="lines">
          <p>Look at the two waveforms. Which clip has a knock?</p>
          <p>Both clips start with the very same laugh. Then A has four knocks and B has one clap. We need yes for A and no for B. <b>Both answers must be right to score.</b></p>
          <p>Imagine a voice assistant that hears each clip once. You ask about laughter first, then about knocking. If it saved the sound for your first question, can it still answer the second?</p>
        </div>
        <p class="cue">Same laugh. A has four knocks. B has one clap. To score, answer Yes for A and No for B.</p>
      </div>
    </section>
    <section class="beat" data-start="45">
      <div class="where"><time>0:45</time><span class="loc">Poster 01</span></div>
      <div>
        <h2>Change only the writing question</h2>
        <p class="point">Point to the third row last.</p>
        <div class="lines">
          <p>We picked this example after scoring. A writer compresses each clip into four vectors. This writer, called Cued, sees a question while storing the sound.</p>
          <p>Each row asks Qwen the same final question about knocking. Qwen never sees its previous answer. Write for laughter, and Qwen says no twice. It misses A. Now write for breathing. Both clips have laughter. Neither is labeled for breathing. <b>The correct answer to the first question flips, yet Qwen still says no twice.</b></p>
          <p>Only when Cued sees the knock question does Qwen get both right.</p>
        </div>
        <p class="cue">The first two cues have opposite labels. Qwen says No twice with either cue. Writing for knocks fixes the pair.</p>
      </div>
    </section>
    <section class="beat" data-start="100">
      <div class="where"><time>1:40</time><span class="loc">Poster 02</span></div>
      <div>
        <h2>Separate two effects</h2>
        <p class="point">Trace the arrows, then point to both intervals.</p>
        <div class="lines">
          <p>Do replies follow the first question’s correct answer? On the left we trained a writer built on a frozen language model. We kept every target correct and changed which memory each question read. When the two correct answers matched in training, both models tended to follow the first label. When they differed, both tended to reverse it.</p>
          <p>That score misses cases like our knock. Back with Cued, we changed only the writing question. We looked at pairs where switching earlier cues left each clip’s reply unchanged. Could writing for the current question help?</p>
          <p>Across 48 new groups, after subtracting losses, those cases gave Qwen nearly 19 extra correct pairs <b>per hundred trials overall</b>. For MiDashengLM, the estimate was 1.2 points. Its interval includes zero.</p>
        </div>
        <p class="cue">Training flips the direction. Each clip’s reply stays the same across earlier cues. Writing for the current question gives Qwen a net 19 more pairs per hundred trials from these cases.</p>
      </div>
    </section>
    <section class="beat" data-start="170">
      <div class="where"><time>2:50</time><span class="loc">Poster 03</span></div>
      <div>
        <h2>We cannot know the next question</h2>
        <p class="point">Follow the green diagram from left to right.</p>
        <div class="lines">
          <p>There’s a catch. Waiting for the next question would mean keeping the full sequence of audio features. Can we save just four vectors up front?</p>
          <p>Follow the green diagram. We train a writer called <b>Fixed</b> to average the audio features four different ways. Before any question arrives, it saves those four vectors. We reuse them for every question. Each time, the frozen model sees only the vectors and the current question. No replay, no previous answer.</p>
        </div>
        <p class="cue">Seeing the target was diagnostic. Fixed pools once, saves four vectors and never replays the audio.</p>
      </div>
    </section>
    <section class="beat" data-start="215">
      <div class="where"><time>3:35</time><span class="loc">Poster 04</span></div>
      <div>
        <h2>How well do the memories transfer?</h2>
        <p class="point">Start with gray. Compare blue and green.</p>
        <div class="lines">
          <p>On the same 48 groups, we compared five training runs per method. We matched training exposure and read four vectors each time. Gray shows the language model writer selected from seven training mixes on development data.</p>
          <p>Compare blue and green. This comparison is post hoc. Both use the same readout. <b>Only Cued sees the first question at writing.</b> Qwen rises from about 30 to 72 percent of pairs correct. MiDashengLM goes from 65 to 73 percent.</p>
        </div>
        <p class="cue">Five fits on the same 48 groups. Blue to green is a post hoc check. Qwen goes from about 30% to 72%, MiDashengLM from 65% to 73%.</p>
      </div>
    </section>
    <section class="beat" data-start="262">
      <div class="where"><time>4:22</time><span class="loc">Poster 04</span></div>
      <div>
        <h2>Return to the knock</h2>
        <p class="point">Point to the caveat and then back to A.</p>
        <div class="lines">
          <p>Against original-only training, Qwen could still lose over five points on original questions. <b>In our test, storing sound before any question helped both models answer more follow-ups correctly.</b></p>
        </div>
        <p class="cue">Qwen could lose over five points against original-only training. Saving sound up front helped both models answer more follow-ups.</p>
      </div>
    </section>
    <aside class="notes">
      <h3>If you are short on time</h3>
      <p>When the next question concerns a different sound, saving four vectors before the question helps both models get more pairs right in our test.</p>
      <p>For a group talk, hand off at 1:40 or 2:50. Leave the timer running between speakers.</p>
    </aside>
    <div class="wrapup"><b>4:40 – 5:00</b>　Pause for a question or finish early. The talk works without audio or a live demo.</div>
  </div>
  <div class="qa">
    <section><h2>What is the twenty-second version?</h2>
      <p>A question about laughter can make a model miss a knock. A different first question can leave exactly the same mistake. Saving four vectors before any question helped both models answer more follow-ups correctly.</p></section>
    <section><h2>What is new beyond audio compression?</h2>
      <p>We can reverse how replies track the first label by changing training assignments. Opposite first cues let us measure failures this direction score misses. We also prove when an extra failure count can certify recovery from summaries. The four vectors give us a practical test of a remedy.</p></section>
    <section><h2>Does the model get its previous answer? What is direction?</h2>
      <p>No. Cross two first cues with two follow-ups. Subtract the share of entirely reversed grids from the share of grids where all four replies follow the first label, then multiply by 100. Under Oppose, the two readers still repeated their own initial predictions @@q_same@@% and @@d_same@@% of the time.</p></section>
    <section><h2>What does the contribution measure?</h2>
      <p>It uses all trials as the denominator. In 48 groups with six Cued fits, giving the current cue improved accuracy by @@q_gain@@ and @@d_gain@@ percentage points overall. Trials with unchanged earlier replies contributed @@q_inv@@ and @@d_inv@@ points. Only Qwen’s interval for that contribution excludes zero. This finding depends on the writer.</p></section>
    <section><h2>What extra count does the theorem need?</h2>
      <p>Let d be the fraction of all trials where the two earlier cues give the same replies and both fail the pair. Let M be accuracy with the current cue. If d exceeds 1 − M, recoveries outweigh losses even if every current error works against us. This bound on the sample is distinct from a sampling interval.</p></section>
    <section><h2>Why use Fixed if the third row already works?</h2>
      <p>That row needs the sequence of audio features until the current question arrives. Fixed learns how to pool in advance. It saves four BF16 vectors, with 4,096 entries each for Qwen and 3,584 for MiDashengLM. That is 32 or 28 KiB per clip.</p></section>
    <section><h2>Why include gray and blue?</h2>
      <p>We picked the best of seven mixes for follow-ups within five points of original accuracy on development data. Qwen chose @@q_mix@@%, MiDashengLM @@d_mix@@%. Each fit used 1,344 mixtures, 10,752 examples and 448 updates. Compute and parameters differ. With the same readout, post hoc gains over Cued are @@q_diff@@ and @@d_diff@@ points.</p></section>
    <section><h2>Why six fits and then five? What happened to original questions?</h2>
      <p>Section 02 reuses six frozen Cued fits. Section 04 uses the same 48 groups but excludes seed 17 used for selection. Against original-only Matched+, Qwen’s original difference was @@q_orig@@ points, with a 95% interval of [@@q_low@@, @@q_high@@]. The lower end missed −5, so retention is unresolved.</p></section>
    <section><h2>Does this transfer to natural recordings?</h2>
      <p>Clotho-AQA scores two human questions on one file. Lab used 1,888 extra human training answers. Only MiDashengLM passed the ten-fit check on 100 files. Qwen passed a separate 30-fit check on those same files. The poster’s 72% result does not estimate conversational performance.</p></section>
  </div>
  <div class="links">
    <h3>Optional examples for discussion</h3>
    <p>These links replay saved answers offline. Keep all four files together. The paper covers the controlled test on pages 3–7 and the natural recordings on pages 8 and 17.</p>
    <div class="quicklinks">
      <a href="four.html#knock-en" target="_blank" rel="noopener">Knocking</a>
      <a href="four.html#confirmation-en" target="_blank" rel="noopener">40 groups</a>
      <a href="four.html#replication-en" target="_blank" rel="noopener">48 groups</a>
      <a href="four.html#mixed-en" target="_blank" rel="noopener">Seven training mixes</a>
      <a href="four.html#mixture-en" target="_blank" rel="noopener">Reuse rate</a>
      <a href="four.html#natural-en" target="_blank" rel="noopener">Natural files</a>
      <a href="four.html#phone-en" target="_blank" rel="noopener">Phone</a>
      <a href="four.html#cutlery-en" target="_blank" rel="noopener">Cutlery</a>
    </div>
  </div>
</article>
<footer><span>When to Bind a Question to Audio Memory</span><span>A0 · 841 × 1189 mm</span></footer>
</main>
<script>
'use strict';
const root = document.documentElement;
const get = id => document.getElementById(id);
const text = (zh,en) => root.lang === 'en' ? en : zh;
const tabs = [...document.querySelectorAll('[data-mode]')];
const headers = {
 script: ['五分鐘講稿','Five-minute talk'],
 card: ['五分鐘提示卡','Cue card'],
 qa: ['現場問答','Poster Q&A']
};
const labels = [
 ['兩段聲音','Look at A and B'],['只換首題','Change the cue'],
 ['兩種效應','Two effects'],['四個向量','Four vectors'],
 ['結果比較','Compare results'],['準備收尾','Wrap up']
];
let used = 0, since = null, loop = null, lastBeat = -1;
const running = () => since !== null;
const elapsed = () => Math.min(300000, used + (running() ? Math.max(0, Date.now()-since) : 0));
function clock(t) {return Math.floor(t/60)+':'+String(t%60).padStart(2,'0')}
function move(el) {
  root.style.setProperty('--scroll', (document.querySelector('.clock').offsetHeight+8)+'px');
  el.scrollIntoView({behavior:'instant', block:'start'});
}
function stage(force=false) {
  const ms=elapsed(), t=Math.floor(ms/1000), left=300-t;
  const beats=[...document.querySelector('article[lang="'+root.lang+'"]').querySelectorAll('.beat')];
  const slot=beats.reduce((n,b,i)=>t>=Number(b.dataset.start)?i:n,0);
  if (t>=300 && running()) {
    clearInterval(loop); loop=null; used=300000; since=null;
  }
  if (force || lastBeat !== slot) {
    document.querySelectorAll('.beat.live').forEach(b=>b.classList.remove('live'));
    if ((ms>0 || running()) && t<300) {
      beats[slot].classList.add('live');
      if (get('follow').checked && running() && root.dataset.view!=='qa') move(beats[slot]);
    }
    lastBeat=slot;
  }
  if (left===0) beats[slot].classList.remove('live');
  const phase = left===0 ? text('時間到','Time is up')
    : t>=280 ? text('保留時間','Buffer')
    : !running() && ms===0 ? text('準備好再開始','Ready to rehearse')
    : text(...labels[slot])+' · '+text('海報 ','Poster ')+beats[slot].querySelector('.loc').textContent.slice(-2);
  if (phase!==get('phase').textContent) get('phase').textContent=phase;
  get('remaining').textContent=clock(left);
  get('remaining').setAttribute('aria-label',text('剩餘 ','Time remaining ')+clock(left));
  get('elapsed').textContent=text('已用 ','Elapsed ')+clock(t)+' / 5:00';
  get('go').textContent=running()?text('暫停','Pause'):t>=300?text('再練一次','Restart'):ms>0?text('繼續','Resume'):text('開始','Start');
  document.body.classList.toggle('ending',t>=262);
  root.style.setProperty('--bar',t/3+'%');
}
function refresh(){
  const mode=root.dataset.view;
  tabs.forEach(b=>b.setAttribute('aria-pressed',String(mode===b.dataset.mode)));
  get('printtitle').textContent=text(...headers[mode])+' · '+text('先問笑聲，還記得敲門嗎？','Can audio memory answer a new question?');
  get('switch').textContent=text('English','中文');
  stage(true);
}
get('go').onclick=()=>{
  if(running()){
    used=elapsed(); since=null;clearInterval(loop);loop=null;
  }else{
    if(used>=300000)used=0;
    since=Date.now();loop=setInterval(stage,250);
  }
  stage(true);
};
get('reset').onclick=()=>{clearInterval(loop);loop=since=null;used=0;stage(true)};
get('switch').onclick=()=>{root.lang=text('en','zh-Hant');refresh()};
get('follow').onchange=()=>stage(true);
get('print').onclick=()=>window.print();
tabs.forEach(b=>b.onclick=()=>{root.dataset.view=b.dataset.mode;refresh()});
document.addEventListener('visibilitychange',()=>{if(!document.hidden)stage()});
const options=new URLSearchParams(location.search);
if(options.get('lang')==='en')root.lang='en';
if(['card','qa'].includes(options.get('view')))root.dataset.view=options.get('view');
refresh();
</script>
</body>
</html>
