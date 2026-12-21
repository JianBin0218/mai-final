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
#cuePanel{border:1px solid #c7d9d1;border-radius:9px;margin:16px 0 18px;padding:14px 15px;background:#f8fbf9}
#cuePanel[hidden]{display:none}
#mixture label,#usage label{display:flex;justify-content:space-between;align-items:center;gap:10px;font-size:14px;font-weight:bold;margin-top:17px}
#mixture input,#usage input{accent-color:var(--teal);width:100%;margin:4px 0 14px;height:26px;cursor:pointer}
#shareValue,#useValue{font-weight:700;font-variant-numeric:tabular-nums;color:var(--teal)}
#mixValue{color:var(--ink);font-size:14px;font-variant-numeric:tabular-nums;font-weight:650;line-height:1.4}
#mixture .hint{margin-bottom:0}
#cuePanel h3{font-size:16px;line-height:1.32;margin:0}
#cuePanel .spaced{flex-wrap:wrap;gap:8px}
#cuePanel table{margin:11px 0 7px;background:white}
#cueWriter{font-weight:600;font-size:13px;width:auto;max-width:100%}
#cuePanel th,#cuePanel td{font-size:13px;padding:5px 8px}
#cuePanel td:first-child{overflow-wrap:anywhere}
#cuePanel .chosen{box-shadow:inset 3px 0 var(--rust)}
#cuePanel .target{background:#daf1eb;font-weight:650}
#cuePanel td small{font-size:11px;font-weight:400}
#cueComment{font-size:13px;line-height:1.52}
#cueLinks{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px}
#cueLinks button{font-size:12px;padding:6px 8px}
.cueRate{font-size:13px;padding:13px 0 0;margin-top:14px;border-top:1px solid var(--line)}
.cueRate h3{font-size:15px;margin:0 0 6px}
.cueRate .tally{gap:8px;padding:2px 0;font-variant-numeric:tabular-nums}
.cueRate b{color:var(--teal)}
.cueRate .hint{margin:5px 0 0}
.cueRate .range{font-size:12px;font-weight:500;white-space:nowrap;color:var(--muted)}
.cueRate b{text-align:right}
#identified .spaced{flex-wrap:wrap;gap:3px}
@media(max-width:545px){#cuePanel{padding:11px 9px}#cuePanel th,#cuePanel td{font-size:12px;padding:6px 3px}#cuePanel td small{display:block}#cueWriter{width:100%}#cueLinks button{flex:auto}#cuePanel table{table-layout:fixed}#cuePanel td:first-child,#cuePanel th:first-child{width:45%}}
[hidden]{display:none!important}
#identified{margin:13px 0 0;padding:12px 0 0;border-top:1px solid var(--line);font-size:13px}
#identified .measure{margin:10px 0 3px}
#identified .measure i{background:var(--ink);opacity:.7}
#identified .measure b{background:var(--teal);outline:2px solid white}
#identified strong{color:var(--teal)}
#fitRuns{display:grid;gap:5px;grid-template-columns:repeat(10,minmax(0,1fr));margin:12px 0}
#fitRuns button{font-variant-numeric:tabular-nums;font-size:12px;display:grid;align-content:end;justify-items:center;border-color:var(--line);padding:5px 0;gap:2px;font-weight:560}
#fitRuns button[aria-pressed=true]{background:#f2f6f4;outline:2px solid var(--ink);outline-offset:-2px}
#fitRuns i{display:block;background:var(--teal);width:55%;max-width:28px;border-radius:2px 2px 0 0}
#fitRuns .flag i{background:var(--rust)}
#fitRuns .flag{color:var(--rust)}
#fitRuns small{font-size:11px}
#fitTrace{display:grid;grid-template-columns:1fr 1fr;gap:6px 17px;font-size:13px}
#fitTrace .spaced{border-bottom:1px solid var(--line);padding:4px 0;gap:4px;flex-wrap:wrap}
#fitTrace .spaced b{margin-left:auto}
#fitTrace strong{grid-column:1/-1}
#fitNote,#retryIntro{margin-top:6px}
#humanGrid #retryChoice,#humanGrid #sizeChoice{margin:10px 0 2px;font-size:13px;max-width:100%}
#humanGrid .retryResult{font-size:14px;padding:8px 0;border-bottom:1px solid var(--line)}
#humanGrid .retryResult strong{display:block}
#humanGrid .retryResult span{font-size:13px;color:var(--muted)}
#humanGrid #retryChoice button,#humanGrid #sizeChoice button{padding:5px 9px}
@media(max-width:650px){#fitRuns{grid-template-columns:repeat(5,minmax(0,1fr))}#fitTrace{grid-template-columns:1fr}}
#humanGrid article,#humanGrid aside{font-variant-numeric:tabular-nums}
#humanGrid h2{margin-bottom:10px}
#humanGrid .rail{width:max-content;max-width:100%;flex-wrap:wrap}
#humanGrid .rail button{padding:5px 13px;flex:1 1 auto}
#humanGrid .selections{display:flex;align-items:end;gap:12px;flex-wrap:wrap;margin:21px 0}
#humanGrid .selections label{flex:1 1 210px;min-width:0}
#humanGrid label span,#humanGrid .criteria{font-size:13px;font-weight:650}
#humanGrid .criteria{display:block;margin-bottom:4px}
#methodChoice{margin-top:4px;font-size:14px;min-height:44px}
#humanGrid .reading{font-size:14px;line-height:1.6;color:var(--muted)}
#humanGrid .take{margin:18px 0}
#humanGrid .eyebrow{margin:0 0 5px}
#humanGrid .sideNote{padding-top:20px;margin-top:23px;border-top:1px solid var(--line)}
#humanGrid .sideNote h3{margin:0;font-size:17px}
#passCount{font-size:35px;line-height:1.3;font-weight:750;margin:9px 0;color:var(--teal)}
#sweep{height:83px;position:relative;margin:19px 0 4px;display:flex;align-items:end;background:linear-gradient(#fff,#f3f6f6);border-bottom:1px solid var(--line)}
#sweep i{display:block;flex:1 1 0}
#sweep .line{height:90px;border-left:2px solid var(--ink);position:absolute;bottom:-1px}
#humanGrid .chart{position:relative;padding:4px 1px 0}
#humanGrid .fieldRow{padding:9px 0;border-bottom:1px solid var(--line)}
#humanGrid .fieldRow .spaced{font-size:14px;gap:4px 10px;flex-wrap:wrap}
#humanGrid .fieldRow .low{color:var(--rust)}
#humanGrid .fieldRow .pass{color:var(--teal)}
#humanGrid .fieldRow .reading{font-size:13px}
.measure{position:relative;height:24px;margin:6px 0 2px;background:#f6f8f7}
.measure i,.measure b,.measure em{display:block;position:absolute}
.measure i{height:3px;top:10.5px;background:currentColor}
.measure b{height:11px;width:11px;border-radius:50%;background:currentColor;top:6.5px;transform:translateX(-50%)}
.measure em{height:24px;top:0;border-left:1px solid #9bb8bd}
.measure em.margin{border-left:2px dashed #182f3e}
#humanGrid .scale{display:flex;justify-content:space-between;font-size:12px;color:var(--muted);align-items:center}
#humanGrid .foot{margin-top:12px;font-size:13px;color:var(--muted)}
@media(max-width:545px){#humanGrid .fieldRow .spaced,#humanGrid .reading{font-size:13px}#humanGrid .scale{font-size:11px}#humanGrid .selections{gap:9px}}

#trainPanel{margin:0 0 16px;padding:19px 22px;display:grid;gap:19px 28px;grid-template-columns:1.1fr 1fr}
#trainPanel[hidden]{display:none}
#usage,#criteria{grid-column:1/-1;min-width:0;margin:0;padding:13px 0 0}
#criteriaCards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,308px),1fr));gap:14px}
#criteriaCards article{min-width:0}
#criteriaCards caption{color:var(--teal);font-size:14px;font-weight:700;line-height:1.4;text-align:left;margin-bottom:6px}
#criteriaCards td,#criteriaCards th{font-size:13px;padding:6px 2px}
#criteriaCards td:not(:first-child){white-space:nowrap;font-weight:620}
#criteriaCards .bad{background:#fff1e9}
#criteria .hint{max-width:none;margin:12px 0}
#criteriaCards td:first-child{max-width:none}
#useRows{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:12px}
#useRows section{display:block;background:#eff5f3;border-radius:8px;padding:13px 15px;min-width:0}
#useRows .tally{align-items:baseline;gap:2px 8px;flex-wrap:wrap;margin:5px 0}
#useRows b{margin-left:auto}
#useRows h3{font-size:15px;margin:0 0 9px;color:var(--teal)}
#useRows .tally:last-child{border-top:1px solid #cadcd7;margin:9px 0 1px;padding-top:6px}
#usage .hint{margin:11px 0 0;max-width:none}
#trainPanel>div{min-width:0}
#trainPanel .eyebrow{margin:0 0 6px}
#trainPanel .reading{margin:5px 0 13px}
#trainPanel h2{margin:0 0 4px}
#recipeControls{display:flex;flex-wrap:wrap;gap:5px;align-items:stretch}
#recipeControls button{font-variant-numeric:tabular-nums;padding:5px 9px;flex:1}
#recipeControls button[data-control]{border-style:dashed;flex:1.8;white-space:nowrap}
#recipeControls button.lock{border:2px solid var(--teal);color:var(--teal)}
#recipeControls button.lock.on{background:var(--teal);color:white}
#recipeMarker{margin:9px 0 0;color:var(--teal);font-size:13px;font-weight:600}
#trainPanel .replica{padding:5px 0;border-bottom:1px solid var(--line)}
#trainPanel .replica b{white-space:nowrap;text-align:right;font-size:14px}
#trainPanel .tally>span{line-height:1.28}
#trainPanel .duo{display:grid;align-items:center;grid-template-columns:minmax(76px,auto) 1fr 68px;gap:5px 11px;margin:8px 0;font-variant-numeric:tabular-nums}
#trainPanel .duo b{text-align:right}
#trainPanel .track{margin:0;height:12px}
#trainPanel .track i{background:var(--ink);height:100%;display:block}
#trainPanel .track i.new{background:var(--rust)}
#trainPanel .track i.static{background:var(--teal)}
#trainPanel .verdict{color:var(--ink);background:#ecf4f1;border-left:3px solid var(--teal);padding:10px 12px;margin:12px 0 0;font-size:14px}
#identified .measure.plus i{background:var(--rust)}
#identified .excess{padding:7px 9px;background:#f4f7f5;font-size:13px;color:var(--ink)}
#identified .spaced{font-variant-numeric:tabular-nums}
@media(max-width:920px){#trainPanel{grid-template-columns:1fr}#trainPanel .replica b{font-size:13px}}
@media(max-width:545px){#trainPanel{padding:15px 13px;gap:13px}#trainPanel .replica{flex-wrap:wrap;gap:3px 8px}#trainPanel .replica b{flex:1 0 auto}#trainPanel .duo{grid-template-columns:auto 1fr 58px;gap:5px 6px}#recipeControls{display:grid;grid-template-columns:repeat(4,1fr)}#recipeControls button{padding:6px 4px;font-size:13px}#trainPanel .verdict{font-size:13px}}
</style>
<body>
<main>
<header><div class="brand"><span class="sig" aria-hidden="true"><b></b><b></b><b></b><b></b></span>When to Bind a Question to Audio Memory</div><button id="language">English</button></header>
<div class="titlebar"><div><h1 id="title"></h1><p class="lead" id="lead"></p></div>
<div class="controls"><select id="study"></select><div class="rail"><button id="qwen">Qwen2-Audio</button><button id="dasheng">MiDashengLM</button></div></div></div>
<div id="trainPanel" class="panel" hidden>
<div>
<p class="eyebrow" id="trainKicker"></p>
<h2 id="trainTitle"></h2>
<p id="trainIntro" class="reading"></p>
<div id="recipeControls" role="group" aria-labelledby="trainTitle"></div>
<p id="recipeMarker"></p>
<div id="trainBars" class="duo"></div>
</div>
<div aria-live="polite"><p class="eyebrow" id="testKicker"></p><h2 id="testTitle"></h2><div id="testDeltas"></div>
<p class="hint" id="trainCI"></p><p class="verdict" id="testConclusion"></p></div>
<details id="criteria" hidden>
<summary id="criteriaTitle"></summary>
<p class="hint" id="criteriaIntro"></p>
<div id="criteriaCards"></div>
</details>
<details id="usage" hidden>
<summary id="useTitle"></summary>
<p class="hint" id="useIntro"></p>
<label for="useRate"><span id="useLabel"></span><output for="useRate" id="useValue"></output></label>
<input type="range" id="useRate" min="0" max="100" step="1" value="10">
<div id="useRows" aria-live="polite"></div>
<p class="hint" id="useNotes"></p>
</details>
</div>
<div class="grid" id="humanGrid" hidden>
<article class="panel">
<p class="eyebrow" id="fieldKicker"></p><h2 id="fieldTitle"></h2>
<p class="reading" id="fieldIntro"></p>
<div class="selections">
<label><span id="criterion"></span><select id="methodChoice"></select></label>
<div><span id="marginTitle" class="criteria"></span><div class="rail" id="tolerance"><button data-k="3">−3</button><button data-k="5">−5</button><button data-k="10">−10</button></div></div>
</div>
<div id="fieldPlot" class="chart" aria-live="polite"></div>
<p class="take" id="fieldSummary"></p>
<p class="foot" id="fieldFoot"></p>
<div class="sideNote">
<h3 id="fitHeading"></h3>
<div class="rail" id="sizeChoice"><button data-size="10"></button><button data-size="30"></button></div>
<p class="reading" id="fitNote"></p>
<div id="fitRuns" role="group" aria-labelledby="fitHeading"></div>
<div id="fitTrace" aria-live="polite"></div>
<p class="foot" id="fitEnd"></p>
</div>
</article>
<aside class="panel">
<p class="eyebrow" id="sweepKicker"></p><h2 id="sweepTitle"></h2>
<p id="passCount"></p>
<p id="sweepDesc" class="reading"></p>
<div id="sweep" aria-hidden="true"></div>
<div id="sweepAxis" class="scale"></div>
<p id="sweepHint" class="foot"></p>
<div class="sideNote"><h3 id="extraTitle"></h3><div id="extraValues"></div><p class="foot" id="extraHint"></p></div>
<div class="sideNote" id="retryPanel">
<h3 id="retryTitle"></h3><p id="retryIntro" class="reading"></p>
<div class="rail" id="retryChoice"><button data-files="original"></button><button data-files="stress"></button></div>
<div id="retryValues" aria-live="polite"></div>
<p id="retryFoot" class="foot"></p></div>
</aside>
</div>
<div class="grid" id="controlledGrid">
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
<div id="cuePanel" hidden>
<div class="spaced"><h3 id="cueHeading"></h3><select id="cueWriter"></select></div>
<table><thead><tr id="cueHeaders"></tr></thead><tbody id="cueRows"></tbody></table>
<p id="cueComment" aria-live="polite"></p>
<div id="cueLinks"><button id="sameCase"></button><button id="directionCase"></button><button id="knock"></button></div>
</div>
<table><thead><tr id="thead"></tr></thead><tbody id="answers" aria-live="polite"></tbody></table>
<div class="spaced actions"><label><select id="reference"></select></label><button id="rescue"></button><button id="miss"></button><button id="swap"></button></div>
<p class="hint" id="tip"></p>
<details id="mixture" hidden>
<summary id="mixTitle"></summary>
<label for="share"><span id="mixLabel"></span><output for="share" id="shareValue"></output></label>
<input type="range" id="share" min="0" max="100" step="1" value="50">
<div id="mixBars"></div>
<p id="mixValue" aria-live="polite"></p>
<p id="mixCaption" class="hint"></p>
</details>
</article>
<aside class="panel" id="aside">
<p class="eyebrow" id="n"></p><h2 id="headline"></h2>
<div class="legend" id="mainRate"></div>
<div id="bars"></div>
<p class="hint" id="baseline"></p>
<div class="readouts" id="stats"></div>
<div class="cueRate" id="cueRate" hidden></div>
<p class="take" id="explain"></p>
<p id="size"></p>
</aside>
</div>
<details id="notes"><summary id="how"></summary><div class="note" id="method"></div><code id="hash"></code></details>
<div class="legal"><span id="credit"></span><span>Multimodal AI Final Project</span></div>
</main>
<script id="natural" type="application/json">@@NATURAL@@</script>
<script id="data" type="application/json">@@PAYLOAD@@</script>
<script>
'use strict';
const archive=JSON.parse(document.getElementById('data').textContent);
const field=JSON.parse(document.getElementById('natural').textContent);
let humanMode=false,margin=5,condition='standard';
let split='fresh',data=archive.fresh,against='matched';
const $=id=>document.getElementById(id);
let lang='zh',model='qwen',g=0,q=2,a=0,b=0,s=0,l=0;
const text=(zh,en)=>lang==='zh'?zh:en;
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const strip=t=>t.replace(/^Can you hear /,'').replace(/\?$/,'');
// Match the paper's decimal half-up convention at values such as 4.925.
const twoDigits=new Intl.NumberFormat('en-US',{minimumFractionDigits:2,maximumFractionDigits:2,useGrouping:false});
const decimal=x=>twoDigits.format(x).replace(/^-0\.00$/,'0.00');
const fmt=x=>decimal(x)+'%';
const point=x=>{const v=decimal(x);return (Number(v)>0?'+':'')+v};
const tag=(id,v)=>{$(id).textContent=v};
let methods=Object.keys(data.models.qwen.readers);
const held=()=>split==='transfer';
const confirmed=()=>split==='confirmation';
const newSet=()=>split==='mixed'||split==='replication';
const adjustable=()=>confirmed()||newSet();
let cueWriter='cued';
const clips=(q,b)=>q<2?[b,b+2]:[b*2,b*2+1];
const initial=(q,a)=>q<2?2+a:a;
const yes=(q,c)=>q<2?q===Math.floor(c/2):q-2===c%2;
const pairData=(k,group,target,first,held,seed,layout,own=false)=>{
  const r=data.models[model].readers[k],i=own?target:initial(target,first);
  return clips(target,held).map(c=>{
    let ix=(group*r.n+(r.n===1?0:seed))*4+c;
    if(k.startsWith('early')||['matched','equal','selected'].includes(k))ix=ix*4+i;
    ix=ix*4+target;
    if(k==='cued'||k==='tuned')ix=ix*3+(own?0:1+first);
    const code=r.letters[ix*2+layout];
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
  if(k.startsWith('early'))return (k==='early00'?'Matched+ · ':text('訓練 ','Train '))+percentTrain(k);
  return {omit:'Omit',blind:'Blind+',matched:text('首題寫入','Matched'),equal:'Matched+',selected:'Matched★',cued:text('首題選取','Early Cued'),tuned:'Cued★',old4:text('四段平均','Four segments'),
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
function cueTrial(k,u,t,keep,j,o){
 const get=(i,q=t,own=false)=>pairData(k,u,q,i,keep,j,o,own);
 const earlier=[get(0),get(1)],partner=[get(0,t^1),get(1,t^1)],target=get(0,t,true);
 const success=v=>Number(v.every(d=>d.ok));
 const e=(success(earlier[0])+success(earlier[1]))/2,now=success(target);
 const locks=earlier[0].every((d,h)=>d.value===earlier[1][h].value);
 const oracle=Number(target.every((_,h)=>earlier.some(v=>v[h].ok)));
 const signs=[0,1].map(h=>{
   const flag=earlier.map((row,i)=>[row[h].value,partner[i][h].value].map(y=>y===(i===keep))).flat();
   return flag.every(Boolean)?1:flag.every(y=>!y)?-1:0;
 });
 const E=signs.some(v=>v!==0);
 if(locks && E)throw Error('Incompatible trial classes');
 return {earlier,target,signs,e,now,g:now-e,S:(signs[0]+signs[1])/2,oracle,kind:E?'E':locks?'I':'B'};
}
function auditCues(k){
 const rec=data.models[model].readers[k], totals={gain:0,S:0,outside:0,gain_I:0,gain_B:0,gain_E:0,vs_oracle:0,D:0};
 let n=0;
 for(let i=0;i<data.groups.length;i++)for(let t=0;t<4;t++)for(let b=0;b<2;b++)
 for(let j=0;j<rec.n;j++)for(let o=0;o<2;o++){
  const v=cueTrial(k,i,t,b,j,o);
  totals.gain+=v.g;totals.S+=v.S;totals.outside+=v.kind==='E'?0:v.g;
  totals['gain_'+v.kind]+=v.g;totals.vs_oracle+=v.now-v.oracle;totals.D+=v.kind==='I'?1-v.e:0;n++;
 }
 for(const key of Object.keys(totals)){
   totals[key]*=100/n;
   if(Math.abs(totals[key]-rec.diagnostic[key])>1e-7)throw Error('Cue recount mismatch '+key);
 }
 return totals;
}
function withInterval(rec,key){
 const v=rec.diagnostic[key];
 if(!rec.intervals)return point(v);
 const limits=rec.intervals[key].map(point);
 return point(v)+'<br><span class="range">['+limits[0]+', '+limits[1]+']</span>';
}
function identification(rec){
 const m=rec.m,p=rec.p,s=rec.diagnostic.S,j=rec.diagnostic.gain_I,d=rec.diagnostic.D;
 const bound=100+m-2*p,margin=m+d-100;
 const lo=Math.max(-p,m-100),hi=Math.min(m,100-p-Math.abs(s),bound,bound/2);
 const l2=Math.max(-p,margin),h2=Math.min(d,m,bound-d);
 if(j<l2-1e-8||j>h2+1e-8||Math.abs(rec.limits[0]-lo)+Math.abs(rec.limits[1]-hi)>1e-7||
    Math.abs(rec.limits_d[0]-l2)+Math.abs(rec.limits_d[1]-h2)>1e-7)throw Error('Incompatible cue bounds');
 const left=Math.min(lo,0),right=Math.max(hi,0),pad=Math.max(1,.055*(right-left));
 const x=t=>100*(t-left+pad)/(right-left+2*pad);
 const v=t=>point(t).replace('-','−');
 const band=(lower,upper,caption,style)=>'<div class="measure '+style+'" aria-hidden="true"><em style="left:'+x(0)+'%"></em>'+
   '<i style="left:'+x(lower)+'%;width:'+(x(upper)-x(lower))+'%"></i><b style="left:'+x(j)+'%"></b></div>'+
   '<div class="spaced"><span>'+v(lower)+'</span><span>'+caption+'</span><span>'+v(upper)+'</span></div>';
 return '<div id="identified"><div class="spaced"><strong>'+text('首題同答的貢獻','Invariant contribution')+
  '</strong><b>'+withInterval(rec,'gain_I')+'</b></div>'+
  band(lo,hi,text('只知 M、P、S','Given M, P, S'),'')+band(l2,h2,text('再加上 d','Adding d'),'plus')+
  '<p class="excess">'+text('兩個首題同答且失敗的比例 d 為 ','Invariant failures d account for ')+fmt(d)+
  text('，當前題的失敗率為 ',' of all pairs. Current failures account for ')+fmt(100-m)+
  text('。差值為 ',' with a difference of ')+v(margin)+text(' 點。',' pp. ')+
  (margin>1e-8?text('這些摘要足以保證樣本內有正增益。','These summaries guarantee a positive contribution in this sample.'):
    text('只憑這些摘要，仍無法保證正增益。','These summaries alone cannot guarantee a positive contribution.'))+'</p>'+
  '<p class="hint">'+text('兩條線共用刻度，表示與樣本摘要相容的範圍（百分點）。圓點是逐題計算的結果。抽樣誤差另用信賴區間表示。','Both lines show compatible values on the same scale in points. Dots use joint answers. Sampling intervals address a separate uncertainty.')+'</p></div>';
}
function percentTrain(k){return (Number(k.slice(5))*6.25)+'%'}
function trainingPanel(){
 const visible=newSet()&&!humanMode;
 $('trainPanel').hidden=!visible;
 criteriaPanel();
 usagePanel();
 if(!visible)return;
 const config=data.models[model],rec=config.readers;
 const ci=(v,bounds)=>point(v)+' ['+bounds.map(point).join(', ')+']';
 const line=(label,value)=>'<div class="tally replica"><span>'+label+'</span><b>'+value+'</b></div>';
 const isTraining=split==='mixed';
 $('recipeControls').hidden=!isTraining;
 $('recipeControls').replaceChildren();
 const level=(name,v,style='')=>'<span>'+name+'</span><div class="track"><i class="'+style+'" style="width:'+v+'%"></i></div><b>'+fmt(v)+'</b>';
 if(!isTraining){
  const z=rec.cued,d=config.sensitivity,summary=r=>ci(r.mean,r.paired);
  tag('trainKicker',text('只改寫入提示 · 48 組 · 六個種子','Cue substitution · 48 quartets · six fits'));
  tag('trainTitle',text('兩個首題都給相同答案時，還有多少能救回？','How much changes when both earlier answers agree?'));
  tag('trainIntro',text('同一個 Cued 選取器看到當前題或兩種不同首題。下方可以逐題檢查。這裡保留全部六個種子，混合訓練比較另排除選模種子。','The same Cued selector sees the target or either earlier question. Inspect individual trials below. This comparison retains all six fits. The training comparison excludes the pilot.'));
  tag('recipeMarker',text('Cued 成對正確率','Cued paired accuracy'));
  $('trainBars').innerHTML=level(text('當前提示','Current cue'),z.m)+level(text('先前提示','Earlier cue'),z.p,'new');
  tag('testKicker',text('敏感度分析 · 百分點','Sensitivity · Percentage points'));
  tag('testTitle',text('排除完整追隨或反轉後的貢獻','Contribution outside full directional grids'));
  $('testDeltas').innerHTML=line(text('全部 48 組','All 48 quartets'),ci(z.diagnostic.outside,z.intervals.outside))+
   line(text('24 個名稱等權','Equal weight by name'),summary(d.weighted))+
   line(text('拿掉種子 17','Omit fit 17'),summary(d.omit))+line(text('前 32 組','First 32 quartets'),summary(d.first));
  tag('trainCI',text('95% 區間重抽聲源組與訓練種子。前 32 組另排除舊 40 組的上傳者。','95% intervals resample quartets and fits. The first 32 exclude uploaders of the previous 40 quartets.'));
  tag('testConclusion',text('兩個首題同答部分的淨增益為 ','Net contribution on invariant pairs is ')+ci(z.diagnostic.gain_I,z.intervals.gain_I)+text(' 點。所有貢獻都除以全部試次。',' pp. All contributions use the full trial count.'));
  return;
 }
 const spec=config.training,policy=spec.selected,control=Object.hasOwn(spec.controls,against);
 const row=k=>spec.grid.find(z=>z.k===Number(k.slice(5)));
 const value=row(against),threshold=spec.grid[0].M-5;
 tag('trainKicker',text('訓練時的換題比例 · 每次 10,752 題次','Cross-slot share in training · 10,752 examples per fit'));
 tag('trainTitle',text('讓寫入器練習換題，原題還能保住嗎？','Can the writer learn reuse and keep original accuracy?'));
 tag('trainIntro',text('固定音訊、答案、讀取題及 448 次更新，只改寫入器讀到哪一題。切換比例會同步更新下方的逐題比較。','Keep the audio, answers, read prompts and 448 updates fixed. Change only the writing stem. Select a fraction to update the pair below.'));
 for(const k of [...Object.keys(spec.changes).sort(),...Object.keys(spec.controls)]){
   const aux=Object.hasOwn(spec.controls,k);
   const button=document.createElement('button');
   button.textContent=aux?label(k):percentTrain(k);button.dataset[aux?'control':'recipe']=k;
   button.classList.toggle('lock',k===policy);button.classList.toggle('on',k===against);
   button.setAttribute('aria-pressed',String(k===against));
   button.setAttribute('aria-label',aux?label(k):text('換題訓練 ','Training fraction ')+percentTrain(k)+(k===policy?text('，開發集選定',', selected on development'):''));
   button.onclick=()=>{against=k;if(!aux)cueWriter=k;$('miss').disabled=$('rescue').disabled=false;display();document.querySelector('#recipeControls .on').focus({preventScroll:true})};
   $('recipeControls').append(button);
 }
 if(control){
   tag('recipeMarker',text('Omit 只在使用時拿掉首題，沿用 Matched+ 權重。Blind+ 在訓練時也拿掉。兩者都只寫一份，原題與換題相等。','Omit removes the writing question using Matched+ weights. Blind+ also trains without it. Both write once, so original and follow-up accuracy coincide.'));
 }else tag('recipeMarker',text('開發集保留原題至少 ','On development, require original accuracy ≥ ')+fmt(threshold)+
    text('，再選換題最高的比例。選出 ',' and maximize follow-up accuracy. Selected ')+percentTrain(policy)+
    text('。這一組的原題／換題為 ',' · This recipe, original / follow-up ')+fmt(value.M)+' / '+fmt(value.P)+
    (value.M>=threshold?text('，原題達標。',' · Eligible.'):text('，原題未達標。',' · Below the threshold.')));
 $('trainBars').innerHTML=level(text('測試原題','Original'),rec[against].m)+level(text('測試換題','Follow-up'),rec[against].p,'new')+
    level('Fixed',rec.fixed.p,'static');
 tag('testKicker',text('48 組新聲源 · 五個非選模種子','48 new quartets · five nonpilot fits'));
 tag('testTitle',control?label(against)+text(' · 不給寫入問題',' · No writing question'):percentTrain(against)+(against===policy?text(' · 開發集選定',' · Development choice'):text(' · 探索比較',' · Descriptive comparison')));
 const cmp=z=>ci(z[0],z.slice(1));
 const values=control?spec.controls[against]:spec.changes[against];
 $('testDeltas').innerHTML=line(text('相對 0% 的原題變化','Original vs. 0%'),cmp(values.M))+
   line(text('相對 0% 的換題變化','Follow-up vs. 0%'),cmp(values.P))+
   (control?line(text('Blind+ 減 Omit','Blind+ − Omit'),cmp(spec.refit))+line(text('Fixed 減此寫入器','Fixed − this writer'),cmp(config.ci['vs_'+against])):
   line(text('Fixed 減此比例的原題','Fixed − this recipe, original'),cmp(config.ci['orig_'+against]))+
   line(text('Fixed 減此比例的換題','Fixed − this recipe, follow-up'),cmp(config.ci['vs_'+against])));
 tag('trainCI',text('單位為百分點。95% 區間重抽聲源組和訓練種子。首題寫入器之間配對抽取，與 Fixed 比較時獨立抽取。','Points and 95% intervals over quartets and fits. Fit draws are paired between early writers and independent for Fixed.'));
 if(control){
  tag('testConclusion',text('這是補充對照。Blind+ 減 Omit 固定使用方式，測重新訓練的效果。Fixed 也換了寫入架構與讀取位置。','Secondary control. Blind+ minus Omit measures retraining under identical readout. Fixed also changes the writer architecture and read positions.'));
  return;
 }
 const passed=b=>b?text('達標','met'):text('未達標','unmet');
 const outcome=policy==='early00'?
    text('開發集保留原本的 0% 配方，與基準完全相同，換題增益為零。','Development kept the original 0% recipe, so the follow-up gain over baseline is zero.'):
    text('開發集選定 ','Selected on development ')+percentTrain(policy)+text('。改善換題並保留原題的檢定','. Joint improvement and retention criterion ')+passed(spec.decisions.policy)+text('。','.');
 const selection=text('Fixed 相對選定配方的三項檢驗',' Fixed vs. this choice · three criteria ')+passed(spec.decisions.fixed_selected)+text('。','.');
 const zero=policy==='early00'?'':text('若對照改成只練原題的 Matched+，原題差異下限為 ',' Against original-only Matched+, the lower endpoint for original accuracy is ')+
    point(config.ci.orig_early00[1])+text(' 點，保留判準',' pp. Retention criterion ')+passed(spec.retains_zero)+text('。','.');
 tag('testConclusion',outcome+selection+zero);
}

function criteriaPanel(){
 const show=split==='mixed'&&!humanMode;
 $('criteria').hidden=!show;
 if(!show)return;
 const spec=data.models[model].training,selected=percentTrain(spec.selected);
 tag('criteriaTitle',text('查看三項判準 · 哪個比較通過？','Which comparison passes all three criteria?'));
 tag('criteriaIntro',text('每格是 95% 區間的下限。左欄只重抽聲源組，右欄再重抽訓練種子。兩者都必須保留原題、提高換題成對正確率，且換題單題優於猜測。選定比例由開發集決定。','Each value is the lower endpoint of a 95% interval. Resample quartets alone, then quartets and fits. Both must retain original pairs, improve follow-up pairs and beat chance on single follow-ups. The choice is fixed on development data.'));
 const comparison=(key,title)=>{
    const samples=spec.tests[key];
    const row=(name,index,ok)=>{
      const cell=values=>{
        const v=values[index],pass=ok(v);
        return '<td class="'+(pass?'good':'bad')+'">'+(pass?'✓ ':'✗ ')+(index===2?fmt(v):point(v))+'</td>';
      };
      return '<tr><td>'+name+'</td>'+samples.map(cell).join('')+'</tr>';
    };
    const status=spec.decisions[key]?text('通過','Met'):text('未通過','Missed');
    return '<article><table data-contrast="'+key+'"><caption>'+title+' · '+status+'</caption>'+
     '<thead><tr><th>'+text('判準','Criterion')+'</th><th>'+text('聲源組','Quartets')+'</th><th>'+text('再加種子','+ fits')+'</th></tr></thead><tbody>'+
     row(text('原題差 ≥ −5 點','Original ≥ −5 pp'),0,v=>v>=-5)+
     row(text('換題差 > 0 點','Follow-up > 0 pp'),1,v=>v>0)+
     row(text('單題 > 50%','Single > 50%'),2,v=>v>50)+'</tbody></table></article>';
 };
 const label=text('選定 ','Choice ')+selected;
 $('criteriaCards').innerHTML=comparison('policy',label+' − Matched+')+
   comparison('fixed_selected','Fixed − '+label)+comparison('fixed_zero','Fixed − Matched+');
}
function usagePanel(){
 const show=split==='mixed'&&!humanMode;
 $('usage').hidden=!show;
 if(!show)return;
 const config=data.models[model],arms=Object.keys(config.training.changes).sort();
 const x=Number($('useRate').value);
 tag('useTitle',text('事後試算 · 如果只有部分問題換題，Fixed 還有優勢嗎？','Post hoc · How often does the question need to change?'));
 tag('useIntro',text('把原題和換題依比例混合，兩類內的題目分布不變。比較 Fixed 與全部七種首題訓練配方。最強配方取自測試平均，僅供比較。','Reweight original and changed requests, keeping each question pool fixed. Compare Fixed to all seven early recipes. The strongest recipe at this share uses the test averages.'));
 tag('useLabel',text('使用時的換題比例','Requests that change question'));
 tag('useValue',x+'%');
 const row=(label,val)=>'<div class="tally"><span>'+label+'</span><b>'+val+'</b></div>';
 const count=n=>n.toLocaleString('en-US');
 const card=(unit,title)=>{
  const r=config.usage[unit],v=r.means,c=r.crossed,best=arms[v.best[x]];
  return '<section data-unit="'+unit+'"><h3>'+title+'</h3>'+
    row(text('最強首題配方的訓練比例','Best early training fraction'),percentTrain(best))+
    row(text('Fixed 減最強配方','Fixed minus best early score'),point(v.gap[x])+text(' 點',' pp'))+
    row(text('此比例全勝次數','Wins here'),count(c.point_count[x]))+
    row(text('此比例至 100% 全勝次數','Wins from here through 100%'),count(c.range_count[x]))+
    row(text('至少 19,500 次的最低比例','First rate with ≥19,500 such wins'),
        c.first_percent===null?text('未達','None'):c.first_percent+'%')+'</section>';
 };
 $('useRows').innerHTML=card('pair',text('成對 · 兩段都答對','Pair · both recordings correct'))+
    card('single',text('單題 · 每段分開計分','Single · score each answer'));
 tag('useNotes',text('重抽聲源組與訓練種子 20,000 次。全勝指在同一次重抽中嚴格勝過七種配方。最低比例逐 1% 檢查，且要求到 100% 一路領先。這是樣本穩定度，無法推估真實換題率或保證部署效果。原題保留判準不變。','Each of 20,000 draws resamples quartets and fits. A win requires beating all seven recipes in that draw. The last row checks each whole percentage and requires a win at all higher shares too. This describes stability on this sample. It gives no population guarantee or real use rate. The original retention rule stays separate.'));
}
function compareMix(){
  $('mixture').hidden=!confirmed();
  if(!confirmed())return;
  const record=data.models[model],mix=record.mix[against];
  const share=Number($('share').value),x=share/100;
  const earlier=record.readers[against],fixed=record.readers.fixed.p;
  const expected=(1-x)*earlier.m+x*earlier.p;
  const [lo,hi]=mix.bands[share];
  const pp=text(' 點',' pp');
  tag('mixTitle',text('如果只有部分問題會換題呢？','What if only some requests change the question?'));
  tag('mixLabel',text('換題比例','Share of changed questions'));
  tag('shareValue',share+'%');
  const compare=(name,v,hue)=>'<div class="tally bar"><span>'+name+'</span><b>'+fmt(v)+'</b></div><div class="track"><i style="width:'+v+'%;background:var(--'+hue+')"></i></div>';
  $('mixBars').innerHTML=compare(label(against),expected,'rust')+compare('Fixed',fixed,'teal');
  tag('mixValue',text('Fixed 的差距 ','Fixed minus ' + label(against)+' · ')+point(fixed-expected)+pp+' ['+point(lo)+', '+point(hi)+']');
  const different=mix.intersection===undefined?'':mix.intersection>=0?
    text('兩個樣本平均值在換題率 '+fmt(mix.intersection)+' 時相同。','The two sample means coincide at '+fmt(mix.intersection)+' changed questions. '):
    text('在這批樣本中，全部問原題時 Fixed 的平均值也較高。','On this sample Fixed also has the higher mean at zero changes. ');
  tag('mixCaption',different+text('事後試算。依比例加權原題和換題，兩類內部的題目分布固定。每個比例的 95% 區間重抽整組聲源和訓練種子。原題的 −5 點判準不變。','This post hoc calculation reweights the same original and follow-up pairs. Each pointwise 95% interval resamples quartets and fits together. The −5 point rule for original pairs stays separate.'));
}
function showCue(st,truth){
 const set=data.models[model].readers;
 const supported=['omit','blind'].includes(against)?[]:Object.keys(set).filter(k=>set[k].diagnostic);
 $('cuePanel').hidden=$('cueRate').hidden=!supported.length;
 if(!supported.length)return;
 if(!supported.includes(cueWriter))cueWriter=supported.includes('cued')?'cued':supported[0];
 const k=cueWriter,v=cueTrial(k,g,q,b,s,l),r=set[k],d=r.diagnostic;
 const name=k=>k==='cued'?'Cued':k==='matched'?'Matched':label(k);
 tag('cueHeading',text('同一個寫入器，換三種提示','One writer, three cues'));
 $('cueWriter').setAttribute('aria-label',text('要比較的寫入器','Writer for cue substitution'));
 setSelect('cueWriter',supported.map(n=>[n,name(n)]),k);
 $('cueHeaders').innerHTML=[text('寫入時問','Writing cue'),'I','II',text('成對','Pair')].map(p=>'<th>'+p+'</th>').join('');
 $('cueRows').innerHTML=[...v.earlier,v.target].map((pair,i)=>{
    const word=esc(strip(st[i===2?q:initial(q,i)]));
    const sub=i===2?text('當前題','current'):text('首題正解 ','prior truth ')+truth(i===b);
    const ok=pair.every(y=>y.ok);
    return '<tr class="'+(i===a?'chosen':i===2?'target':'')+'"><td>'+word+' <small>'+sub+'</small></td>'+
      pair.map(y=>'<td class="'+(y.ok?'good':'bad')+'">'+truth(y.value)+'</td>').join('')+
      '<td class="'+(ok?'good':'bad')+'">'+(ok?text('成功','Pass'):text('失敗','Miss'))+'</td></tr>';
 }).join('');
 const kinds={I:text('換兩個首題，兩段的答案都不變。','Both recordings keep the same answers under either earlier cue.'),
   E:text('至少一段錄音的四格全跟隨或全反轉首題真值。','At least one recording follows or inverts the initial truth in all four cells.'),
   B:text('首題會改變答案，但兩段都沒有完整的跟隨或反轉。','An answer changes across earlier cues without a complete follow or invert grid.')};
 const sign=v.signs.map(x=>x===1?'F':x===-1?'R':text('無','none')).join(' / ');
 tag('cueComment',text(v.kind+' 類','Class '+v.kind)+' · '+kinds[v.kind]+' '+text('兩段方向 ','Grids ')+sign+' · '+text('這一對的增益 ','Pair change ')+point(v.g));
 tag('sameCase',text('找首題同答且改善','Find invariant gain'));
 tag('directionCase',text('找跟隨或反轉','Find a full grid'));
 tag('knock',text('敲門範例 · 舊 80 組','Knock example · first 80'));
 for(const button of ['sameCase','directionCase'])$(button).disabled=false;
 const line=(key,n)=>'<div class="tally"><span>'+key+'</span><b>'+n+'</b></div>';
 $('cueRate').innerHTML='<h3>'+name(k)+' · '+text('只換提示','Only the cue changes')+'</h3>'+
   line(text('首題 → 當前題','Earlier → current'),fmt(r.p)+' → '+fmt(r.m))+
   line(text('方向分數 100S','Signed score 100S'),point(d.S))+
   line(text('配對淨增益 G','Net gain G'),withInterval(r,'gain'))+
   line(text('無完整方向的貢獻','Outside full grids'),withInterval(r,'outside'))+
   '<p class="hint">'+text('貢獻以全部題對為分母，改善減去退步，單位為百分點。','Each contribution is wins minus losses over all pairs, in percentage points.')+'</p>'+identification(r);
}
function findCue(kind){
 const n=data.groups.length*data.seeds.length*16;
 const start=((((g*4+q)*2+b)*data.seeds.length+s)*2+l);
 for(let i=1;i<=n;i++){
   let t=(start+i)%n;
   const ol=t%2;t=Math.floor(t/2);const os=t%data.seeds.length;t=Math.floor(t/data.seeds.length);
   const ob=t%2;t=Math.floor(t/2);const oq=t%4,og=Math.floor(t/4);
   const v=cueTrial(cueWriter,og,oq,ob,os,ol);
   if(v.kind===kind&&(kind!=='I'||v.g>0)){
     g=og;q=oq;b=ob;s=os;l=ol;display();return true;
   }
 }
 $(kind==='I'?'sameCase':'directionCase').disabled=true;
 return false;
}
function knockExample(){
  split='fresh';data=archive.fresh;methods=Object.keys(data.models[model].readers);
  g=10;q=2;b=1;a=s=l=0;against=cueWriter='cued';
  $('miss').disabled=$('rescue').disabled=false;display();
}
let runCount=10,runIndex={10:6,30:23},retrySplit='original';
function showFit(j){
 runIndex[runCount]=j;
 const r=(runCount===30?field[model].stability:field[model]).fits[j];
 const entries=[[text('訓練單題','Single · training'),r.train],[text('開發題對','Pairs · development'),r.dev],
  [text('Wide 題對','Wide · pairs'),r.wide],[text('Lab 題對','Lab · pairs'),r.lab]];
 $('fitTrace').innerHTML='<strong>'+text('種子 ','Seed ')+r.seed+'</strong>'+entries.map(([name,val])=>
  '<div class="spaced"><span>'+name+'</span><b>'+fmt(val)+'</b></div>').join('');
 Array.from($('fitRuns').children).forEach((b,i)=>b.setAttribute('aria-pressed',i===j?'true':'false'));
}
function drawLineages(r,print){
 if(!r.stability)runCount=10;
 $('sizeChoice').hidden=!r.stability;
 tag('fitHeading',text('同樣的資料，重新訓練會差多少？','How much do individual fits vary?'));
 const expanded=runCount===30;
 for(const button of document.querySelectorAll('#sizeChoice button')){
   const n=+button.dataset.size,on=n===runCount;
   button.textContent=n===10?text('重現實驗 · 10 次','Replication · 10'):text('穩定性檢查 · 30 次','Separate check · 30');
   button.setAttribute('aria-pressed',String(on));
   button.className=on?'on':'';
   button.onclick=()=>{runCount=n;drawLineages(r,print)};
 }
 const fits=(expanded?r.stability:r).fits;
 tag('fitNote',text('每條是一次 Lab 在原訂 100 段錄音的成對正確率（%）。點選種子查看過程。橘色表示第二輪訓練正確率不超過 50%。','Each bar shows one Lab fit on the original 100 files (% of pairs). Pick a seed to trace training. Orange marks epoch-two accuracy at or below 50%.'));
 $('fitRuns').innerHTML=fits.map(f=>'<button class="'+(f.train<=50?'flag':'')+'" aria-label="'+text('種子 ','Seed ')+f.seed+', Lab '+fmt(f.lab)+'"><small>'+f.lab.toFixed(1)+'</small><i style="height:'+Math.max(f.lab*.92,1)+'px"></i>'+f.seed+'</button>').join('');
 Array.from($('fitRuns').children).forEach((b,i)=>b.onclick=()=>showFit(i));
 showFit(runIndex[runCount]);
 const fixed=expanded?r.stability.original.onlyExchanges:r.onlyExchanges;
 tag('fitEnd',text('上列是 Fixed 第二輪單題和開發題對，下列是 Wide 和人工調整後的 Lab。保留每次訓練。只重抽錄音交換對，Lab 減 Matched 原題為 ','The first row shows Fixed on training questions and development pairs. The second compares Wide and its supervised update Lab. Retaining every fit and resampling exchanges alone gives Lab minus Matched on original pairs of ')+print(fixed)+text(' 點。',' pp.'));
}
function drawRetry(z,print){
 $('retryPanel').hidden=!z;
 if(!z)return;
 tag('retryTitle',text('另做 30 次，訓練失敗有再發生嗎？','Did the flag recur in 30 more runs?'));
 tag('retryIntro',text('同樣錄音，兩邊各另訓練 30 次。用第二輪答對率不超過一半作為警示，Matched 有 0 次，Fixed 有 1 次（種子 4124）。Fixed 發生率的單側 95% 上限是 ','In a separate Qwen check on the same recordings, epoch-two accuracy was at or below 50% for 0/30 Matched and 1/30 Fixed runs (4124). The one-sided 95% upper limit for Fixed is ')+fmt(z.upper)+text('。','.'));
 for(const b of document.querySelectorAll('#retryChoice button')){
   const key=b.dataset.files,on=key===retrySplit;
   b.textContent=key==='original'?text('100 段平衡錄音','100 balanced'):text('另 20 段','20 unbalanced');
   b.setAttribute('aria-pressed',String(on));b.className=on?'on':'';
   b.onclick=()=>{retrySplit=key;drawRetry(z,print)};
 }
 const v=z[retrySplit],rows=[[text('全數保留 · Lab 減 Matched 原題','All fits · Lab minus Matched M'),v.first],[text('若觸發即重訓一次 · 相同差距','One retry on a flag · same gap'),v.retry],[text('重訓帶來的改變','Change from allowing a retry'),v.shift]];
 $('retryValues').innerHTML=rows.map(([label,a])=>'<div class="retryResult"><span>'+label+'</span><strong>'+print(a)+'</strong></div>').join('');
 tag('retryFoot',text('單位為百分點，區間同時重抽錄音與訓練。重訓是次要估算，第二次一定接受。Fixed 平均需訓練 ','Points with 95% intervals over exchanges and fits. The retry estimate always keeps the second attempt. Fixed averages ')+z.attempts.toFixed(3)+text(' 次。重訓帶來的改變仍包含零。每題只讀一份記憶。另 30 次在兩批錄音都過關，原訂十次的判定保持不變。',' attempts. The interval for the change includes zero. Each question uses one record. The 30-run sample passes on both sets. It leaves the ten-fit decision unchanged.'));
}
function displayHuman(){
 const r=field[model],h=r.tests;
 const opts=[
  ['standard',text('原訂題對 · 100 段','All pairs · 100 files')],
  ['both_layouts',text('兩種選項順序皆須答對','Both answer orders')],
  ['novel_stems',text('未逐字重複的題對 · 88 段','Unrepeated stems · 88 files')],
  ['intact',text('上傳者嚴格分開 · 48 段','Strict uploaders · 48 files')],
  ['unanimous',text('三票一致的題對 · 43 段','Unanimous labels · 43 files')]
 ];
 setSelect('methodChoice',opts,condition);
 tag('title',text('換一批訓練，結論還在嗎？','Does the result survive refitting?'));
 tag('lead',text('一段自然錄音，兩個答案相反的問題。兩題都答對才算成功。','On one natural recording, answer two questions with opposite labels correctly.'));
 tag('fieldKicker',text('Clotho-AQA · 訓練隨機性','Clotho-AQA · Training variability'));
 tag('fieldTitle',text('Lab 相對 Matched 原題的準確率變化','Lab minus Matched on original questions'));
 tag('fieldIntro',text('Lab 在不知道問題時就寫好四個向量，另用 1,888 個人類答案訓練。Matched 可以為兩道題各寫一次。橫線是 95% 區間，虛線是容許的損失。','Lab writes four vectors before the questions arrive and uses 1,888 extra human labels in training. Matched may write separately for each target. Bars show 95% intervals. The dashed line marks the allowed loss.'));
 tag('criterion',text('如何計分','Scoring rule'));
 tag('marginTitle',text('容許下限（百分點）','Lower limit required (pp)'));
 for(const button of document.querySelectorAll('#tolerance button')){
    const on=Number(button.dataset.k)===margin;
    button.className=on?'on':'';button.setAttribute('aria-pressed',String(on));
 }
 const entries=[];
 if(condition==='standard'){
   entries.push([text('原始六次 · 同號種子','Original six · same seeds'),r.original],
     [text('六次 · 同號種子配對的完整分布','Six · paired, full law'),r.paired],
     [text('六次 · 獨立重抽的完整分布','Six · independent, full law'),r.independent]);
 }else entries.push([text('原始六次 · 獨立重抽','Original six · independent'),h.six[condition]]);
 if(h.ten)entries.push([text('另十次 · 獨立重抽','Ten fresh · independent'),h.ten[condition]]);
 if(h.sixteen)entries.push([text('合併十六次 · 獨立重抽','All sixteen · independent'),h.sixteen[condition]]);
 const lo=5*Math.floor(Math.min(-11,...entries.map(e=>e[1][1]-1))/5);
 const hi=5*Math.ceil(Math.max(6,...entries.map(e=>e[1][2]+1))/5);
 const x=t=>100*(t-lo)/(hi-lo);
 const num=z=>point(z).replace('-','−');
 const print=z=>num(z[0])+' ['+num(z[1])+', '+num(z[2])+']';
 const profile=z=>'<div class="measure '+(z[1]>=-margin?'pass':'low')+'" aria-hidden="true"><em style="left:'+x(0)+'%"></em><em class="margin" style="left:'+x(-margin)+'%"></em><i style="left:'+x(z[1])+'%;width:'+(x(z[2])-x(z[1]))+'%"></i><b style="left:'+x(z[0])+'%"></b></div>';
 const verdict=z=>z[1]>=-margin?text('達到下限','Limit met'):text('未達下限','Limit missed');
 $('fieldPlot').innerHTML=entries.map(([label,z])=>'<div class="fieldRow"><div class="spaced"><strong>'+label+'</strong><span>'+print(z)+'</span></div>'+profile(z)+'<div class="reading '+(z[1]>=-margin?'pass':'low')+'">'+verdict(z)+'</div></div>').join('')+
   '<div class="scale"><span>−'+Math.abs(lo)+'</span><span>'+text('虛線 −','Boundary −')+margin+text(' 點',' pp')+'</span><span>+'+hi+'</span></div>';
 tag('fieldSummary',text('預先設定為 −5 點。−3 與 −10 是敏感度分析。未達下限表示證據不足以排除較大的損失。這裡只檢查原題保留這一項。','The prespecified limit is −5 pp. The other two settings are sensitivity checks. Missing a limit means larger losses remain compatible with the data. This panel checks original-question retention only.'));
 tag('fieldFoot',text('原訂用 20,000 次重抽。完整分布涵蓋六次訓練的所有重抽可能。其餘用 100,000 次重抽，方法之間共享錄音交換對，各自重抽訓練。新增訓練不會增加獨立錄音數。','The original test used 20,000 draws. Full law integrates over all resamples of the original six fits and exchanges. Other rows use 100,000 draws with shared recording exchanges and independently resampled fits. More fits add no recordings.'));
 drawLineages(r,print);
 drawRetry(r.stability,print);
 tag('sweepKicker',text('固定原訂題對 · 六次訓練','Original scoring · six fits'));
 tag('sweepTitle',text('如果只換種子的配對','Change only the fit pairing'));
 const limits=r.limits.slice().sort((a,b)=>a-b);
 const count=limits.filter(v=>v>=-margin).length;
 tag('passCount',count+' / '+limits.length);
 tag('sweepDesc',text('種配對達到所選下限。下圖依 95% 區間的下限排序。','one-to-one fit pairings meet the selected limit. Each line below is a pairing, ordered by its lower endpoint.'));
 const left=limits[0],right=limits[limits.length-1];
 const n=limits.length;
 $('sweep').innerHTML=limits.map(v=>'<i style="height:'+(9+70*(v-left)/Math.max(right-left,1e-9))+'px;background:'+(v>=-margin?'var(--teal)':'var(--rust)')+'"></i>').join('')+
  (count!==n&&count!==0?'<span class="line" style="left:'+100*(1-count/n)+'%"></span>':'');
 $('sweepAxis').innerHTML='<span>'+num(left)+'</span><span>'+text('下限範圍（點）','Lower endpoints (pp)')+'</span><span>'+num(right)+'</span>';
 tag('sweepHint',text('所有配對的平均差相同。這個比例衡量對配對選擇的敏感度，無法當作成功機率。','All pairings have the same mean difference. This fraction shows sensitivity to the pairing and has no probability interpretation for success.'));
 tag('extraTitle',text('換比較對象與錄音','Other references and recordings'));
 const extra=[[text('Lab 減 Wide','Lab minus Wide'),r.wide],[text('Lab 減完整音訊','Lab minus Raw'),r.raw]];
 if(r.extra.equal)extra.push(['Lab − Matched+',r.extra.equal],['Lab − Matched★',r.extra.selected]);
 if(h.stress)extra.push([text('另 20 段 · Lab 減 Matched','20 other files · Lab minus Matched'),h.stress.standard]);
 $('extraValues').innerHTML=extra.map(([title,z])=>'<div class="fieldRow"><div class="reading">'+title+'</div><b>'+print(z)+'</b></div>').join('');
 tag('extraHint',text('這裡固定用十次新訓練的 Lab 和原訂計分。Matched+ 採用相同訓練量，Matched★ 自選開發集最佳設定，各六次。另 20 段標籤不平衡，單獨列出。','These comparisons use ten fresh Lab fits and standard scoring. Matched+ uses equal exposure. Matched★ uses its own development choice. Each uses six fits. The 20 additional recordings have unbalanced labels and are kept separate.'));
 tag('credit',text('離線展示 · 已封存的區間與配對分布','Offline replay · archived intervals and full pairing distribution'));
 document.documentElement.lang=lang==='zh'?'zh-Hant':'en';
}
function display(){
 document.querySelectorAll('#samples audio').forEach(el=>el.pause());
 const r=data.models[model],m=r.readers,ref=m[adjustable()?against:'matched'].m;
 for(const k of ['qwen','dasheng']){
   $(k).className=k===model?'on':'';
   $(k).setAttribute('aria-pressed',String(k===model));
 }
 tag('title',text('四個向量，換個問題','Four vectors, a different question'));
 tag('lead',text('只替換一種聲音。兩段都答對才算成功。','Replace one sound. The answer must be right on both recordings.'));
 tag('language',text('English','繁體中文'));
 $('study').setAttribute('aria-label',text('測試資料','Study'));
 setSelect('study',[['mixed',text('混合訓練 · 48 組','Mixed training · 48')],['replication',text('提示複驗 · 同 48 組','Cue test · Same 48')],['fresh',text('熟悉名稱 · 80 組','Familiar · 80')],['confirmation',text('同預算驗證 · 40 組','Equal exposure · 40')],['transfer',text('保留名稱 · 80 組','Withheld · 80')],['natural',text('自然錄音 · 訓練穩健性','Natural · Fit sensitivity')]].filter(o=>archive[o[0]]||(o[0]==='natural'&&field[model])),humanMode?'natural':split);
 $('controlledGrid').hidden=$('notes').hidden=humanMode;$('humanGrid').hidden=!humanMode;
 trainingPanel();
 if(humanMode){displayHuman();return}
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
 showCue(st,truth);
 compareMix();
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
 tag('n',text(data.groups.length+' 組聲源 · '+data.seeds.length+' 次訓練',data.groups.length+' quartets · '+data.seeds.length+' fits'));
 tag('headline',held()?text('Wide 成對答對率','Wide paired accuracy'):text('固定四向量的成對正確率','Fixed paired accuracy'));
 const counts=totals('fixed');
 $('mainRate').innerHTML='<div class="big">'+fmt(m.fixed.p)+'</div><p class="hint">'+text('換題後答對 ','Correct after a change · ')+counts.hit.toLocaleString('en-US')+' / '+counts.n.toLocaleString('en-US')+text(' 次成對試驗',' paired trials')+'</p>';
 $('bars').innerHTML=methods.map(k=>{
  const p=m[k].p;
  return '<div class="tally bar"><span>'+label(k)+'</span><b>'+fmt(p)+'</b></div><div class="track"><i style="width:'+p+'%;background:'+(k==='fixed'?'var(--teal)':k==='matched'?'var(--rust)':'#6c899b')+'"></i><span class="dot" style="left:'+ref+'%"></span></div>';
 }).join('');
 tag('baseline',text('虛線代表','Dashed line · ')+label(adjustable()?against:'matched')+text('回答原題的成對率 ',' on original questions ')+fmt(ref));
 const row=(label,v)=>'<div class="tally"><span>'+label+'</span><b>'+v+'</b></div>';
 const delta=(pts,ci)=>point(pts)+(ci?'<br><small>['+point(ci[1])+', '+point(ci[2])+']</small>':'');
 const contrast=(key,description)=>row(description,delta(m.fixed.p-m[key].p,r.ci['vs_'+key]));
 if(!adjustable())$('stats').innerHTML=contrast('matched',text('換題相對 Matched（點）','New vs. Matched (pp)'))
   +row(text('原題相對 Matched（點）','Original vs. Matched (pp)'),delta(m.fixed.p-ref,r.ci.delta_M))
   +(against==='matched'?'':contrast(against,text('換題較','New vs. ')+label(against)+text('（點）',' (pp)')));
 if(adjustable()){
   $('stats').innerHTML=contrast(against,text('換題較 ','Follow-up vs. ')+label(against)+text('（點）',' (pp)'))+
     row(text('原題較 ','Original vs. ')+label(against)+text('（點）',' (pp)'),delta(m.fixed.m-ref,r.ci['orig_'+against]));
 }
 tag('explain',held()?text('同一個模型、同一段聲音。先分別替換決定權重的分數和被加權的特徵，再同時替換兩者。最後存下的仍是四個向量。','The encoder output stays fixed. Change the scores that set the weights, the features being averaged, or both. Each file still holds four vectors.'):text('先把整段聲音存成四個向量。提問時只讀這四個向量，無須記住第一題或重新聽音訊。','The writer saves four embeddings before any question. One call reads them without the first question or the original recording.'));
 tag('size',(model==='qwen'?'32 KiB · 4 × 4,096':'28 KiB · 4 × 3,584')+' BF16 · '+text('每段 10.25 秒','10.25 s per recording'));
 tag('how',text('計分、對照與適用範圍','Scoring, controls and scope'));
 const notes=[
 text('每組有四個聲源，分成前後兩對候選聲音。選定其中一半不變，替換另一半。首題問不變的那一半，當前問題問被替換的聲音。每段獨立判定，兩段必須一有一無，而且方向正確。','A quartet supplies two possible sounds for each half. Hold one half fixed and substitute the other. The first question concerns the fixed half. The current question concerns the changed half. Both answers must be correct independently.'),
 text('每組有八對比較，每對可以搭配兩種首題、兩種選項順序和各別訓練。差距以百分點計。重複次數不等於獨立錄音數。括號為以整組聲源重抽 20,000 次的 95% 區間。','Each quartet has eight pairs with two possible first questions, two answer orders and repeated training fits. The trials are dependent. Differences are in percentage points. Intervals use 20,000 resamples of complete source quartets.'),
 held()?text('固定四向量先把編碼器特徵投影並壓成四位元，再計算注意力和加權平均。「只換打分」使用原始特徵計算注意力分數。「只換特徵」沿用原權重，直接加權原始特徵。Wide 在兩步都使用原始特徵。每次提問都只讀四個向量。','Fixed four scores and pools four-bit projected features. Keys only computes attention scores from the original features. Values only uses the original features for pooling with the old weights. Wide uses the original features for both. Each question reads four embeddings.'):text('完整讀取和四段平均都使用同容量的四位元檔案。四段平均會先選出讓段內誤差最小的分界。Qwen 使用兩次模型呼叫，MiDashengLM 使用一次。當前題選取先掃過所有資料再取四個向量。固定四向量在寫入時就已完成選取。兩者用相同的時間位置和注意力權重修正。','Full and four-segment reads start with four-bit features of equal file size. The segments minimize within-segment error. Qwen uses two calls, MiDashengLM one. Current cue scans the whole record for each request. Fixed four finishes pooling at ingestion. Both use the same timing and attention-mass adjustments.'),
 held()?text('這批錄音和上傳者都沒用過。題目名稱沿用較早評估的詞彙，未出現在寫入器訓練中。無法排除預訓練或相關概念的影響。','These recordings and uploaders are new. The question stems occurred in earlier evaluations and were withheld from writer fitting. Related concepts or pretraining exposure remain possible.'):text('這裡顯示既有作答紀錄，可以找出成功和失敗的例子。聲音名稱在訓練中出現過。這項測試無法代表任意長度、未見名稱或自由對話。','This display replays logged choices, including failures. Sound names occurred in training. These results apply to controlled substitutions, familiar names and a fixed duration.')
 ];
 if(!held()){
   notes.push(text('每個方向格固定一段錄音，交叉配對兩個首題和兩個當前問題。四格全同首題正解為 F，全相反為 R。100S 是兩者比例相減後乘百。E 代表任一錄音有完整 F 或 R。I 代表兩段對所選當前問題的回答各自不受首題切換影響。B 是其餘。當前提示的成對成功指標減去兩個首題提示的平均成功率，得到本對淨變化。','Each grid crosses both earlier and both target questions on one recording. F follows the initial truth throughout. R inverts it. 100S is their difference in percentage units. E marks a full F or R on either recording. I marks identical answers under both earlier cues on each recording for this target. B covers the rest. Pair change is current success minus average success under the two earlier cues.'));
 }
 if(confirmed()){
   notes[1]=text('區間以 20,000 次重抽整組聲源和訓練種子計算。兩方法共用抽到的種子序號，論文另列獨立重抽。','Intervals use 20,000 joint resamples of entire quartets and fit seeds. The same seed indices are used across writers. The report also examines independent resampling.');
   notes[3]=text('40 組涵蓋 160 個新聲源，來自 160 位不同的上傳者。18 個名稱在訓練用過。已排除兩批各 80 組和主要訓練、開發資料的上傳者。141 位上傳者仍有其他檔案出現在歷史清單。','The 40 quartets use 160 distinct new sources and uploaders, and 18 familiar names. The uploaders differ from the two previous 80-group studies and the main training and development sets. Earlier inventories contain other files by 141 of these uploaders.');
   notes[2]=text('Matched 原本用 192 段訓練。Matched+、Cued 與 Fixed 都用相同 1,344 段、448 次更新和 10,752 題次。星號是按各方法開發分數選出的版本，可能與等量版本相同。上表只改寫入提示，下表比較不同系統。','Matched used 192 mixtures. Matched+, Cued and Fixed share 1,344 mixtures, 448 updates and 10,752 question exposures. Stars indicate separate development selection, which can choose the same fit. The first table changes only the cue. The second compares systems.');
   tag('explain',text('同樣的訓練題次，仍可能有不同的計算量。請分開看同一寫入器換提示，以及改用固定四向量的效果。','Equal exposure can require different compute. Compare changing a cue within one writer separately from switching to Fixed.'));
 }
 if(newSet()){
   tag('title',text('四個向量，兩種訓練目標','Four vectors, two training objectives'));
   tag('lead',text('原題與換題都要求同一題在兩段錄音上各自答對。','Original and follow-up scores require both recordings to be answered correctly.'));
   notes[1]=text('區間使用 20,000 次整組錄音及訓練種子重抽。兩次讀取分開進行。比較不同系統時 Fixed 獨立抽取種子。','Intervals use 20,000 draws of entire source quartets and fits. Each read is separate. Fit samples for Fixed are independent in system comparisons.');
   notes[2]=text('首題寫入器看到一題，讀取器拿到四個向量和另一題或原題。0% 使用 Matched+。Fixed 不接收任何寫入問題。兩者都只讀四個向量，架構和最佳化方法仍有差別。','An early writer gets a question. The reader gets four vectors and either the same or another question. At 0% we use Matched+. Fixed writes without seeing any question. Architecture and optimization differ.');
   notes[3]=text('192 個來源檔與上傳者各不重複，聲音名稱在訓練中出現過。43 位上傳者有其他錄音出現在舊 40 組。新測試和提示複驗用同樣的 48 組，不重複計算。','The 192 source files have distinct uploaders and familiar names. Of these uploaders, 43 also contributed different files to the prior 40 quartets. Both new views share the same 48 quartets.');
   tag('explain',text('圖表比較系統，逐題區只替換同一個寫入器的提示。原題是寫入時就看到讀取題，換題則先問另外一個聲音。','The plot compares systems. The cue table holds one writer fixed. Original means it saw the read question. For follow-ups it saw a question about the other sound.'));
 }
 if(split==='mixed'){
   notes[2]+=text(' Omit 沿用 Matched+ 權重但去掉首題。Blind+ 在訓練時就拿掉首題。它們使用相同的語言模型架構和讀取位置。',' Omit drops the writing question on Matched+ weights. Blind+ omits it during training as well. Both retain the language-model writer and read positions.');
 }
 if(split==='replication'){
   tag('title',text('同一個寫入器，換回當前題','One writer, a different cue'));
   tag('lead',text('比較兩種首題提示和當前提示在同一對錄音上的回答。','Compare two earlier questions and the current question on the same recordings.'));
 }
 $('method').innerHTML=notes.map(t=>'<p>'+esc(t)+'</p>').join('');
 tag('hash','SHA-256 · '+r.sha+(r.control_sha?' · Omit / Blind+ · '+r.control_sha:''));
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
 humanMode=key==='natural';if(humanMode){display();return}
 split=key;data=archive[key];methods=Object.keys(data.models[model].readers);
 against=newSet()?data.models[model].focus:held()?'frame':confirmed()?'equal':'matched';cueWriter=newSet()?against:confirmed()?'equal':'cued';g=0;q=2;a=b=s=l=0;
 $('miss').disabled=$('rescue').disabled=false;display();
}
$('cueWriter').onchange=()=>{cueWriter=$('cueWriter').value;against=cueWriter;$('miss').disabled=$('rescue').disabled=false;display()};
$('share').oninput=compareMix;
$('useRate').oninput=usagePanel;
$('sameCase').onclick=()=>findCue('I');
$('directionCase').onclick=()=>findCue('E');
$('knock').onclick=()=>knockExample();
$('methodChoice').onchange=()=>{condition=$('methodChoice').value;displayHuman()};
for(const button of document.querySelectorAll('#tolerance button'))button.onclick=()=>{margin=Number(button.dataset.k);displayHuman()};
$('study').onchange=()=>selectStudy($('study').value);
$('reference').onchange=()=>{against=$('reference').value;if(data.models[model].readers[against].diagnostic)cueWriter=against;$('miss').disabled=$('rescue').disabled=false;display()};
$('language').onclick=()=>{lang=lang==='zh'?'en':'zh';display()};
for(const k of ['qwen','dasheng'])$(k).onclick=()=>{
 if(!humanMode && newSet() && against===data.models[model].focus)cueWriter=against=data.models[k].focus;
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
// The guide links to the controlled and natural analyses and three post-hoc examples.
function openExample(){
 const [key,language]=location.hash.slice(1).split('-');
 lang=language==='en'?'en':'zh';
 model='qwen';humanMode=false;
 if(key==='natural'&&field.qwen){margin=5;condition='standard';selectStudy('natural');return}
 if((!key||key==='mixed'||key==='replication')&&archive.mixed){selectStudy(key==='replication'?key:'mixed');return}
 if(key==='knock'){knockExample();return}
 if(key==='mixture'&&archive.confirmation){selectStudy('confirmation');$('mixture').open=true;$('mixture').scrollIntoView({block:'center'});return}
 if(key==='confirmation'&&archive.confirmation){selectStudy('confirmation');cueWriter=against='cued';display();return}
 const example=key==='phone'?[78,2]:key==='cutlery'?[74,0]:null;
 if(!example){selectStudy(key==='transfer'?'transfer':key==='fresh'||!archive.confirmation?'fresh':'confirmation');return}
 split='transfer';data=archive[split];methods=Object.keys(data.models[model].readers);
 [g,q]=example;a=b=1;s=l=0;against='frame';
 $('miss').disabled=$('rescue').disabled=false;display();
}
window.addEventListener('hashchange',openExample);
openExample();
</script>
</body></html>
