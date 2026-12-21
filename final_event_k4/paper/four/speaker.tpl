<!doctype html>
<html lang="zh-Hant">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>When to Bind a Question to Audio Memory · Talk guide</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#102f43;background:#f0f4f2;font:17px/1.58 "Lato","Noto Sans TC",sans-serif}
main{max-width:820px;margin:20px auto;background:white;border-top:6px solid #036a60;padding:26px 5% 34px}
nav,footer{display:flex;align-items:center;gap:14px;flex-wrap:wrap;color:#486172;font-size:.9rem}
a{color:#08685f;text-underline-offset:4px}button{font:inherit;border:1px solid #bdcec5;color:inherit;border-radius:7px;margin-left:auto;padding:6px 14px;background:white;cursor:pointer}
h1{font-size:clamp(1.7rem,4.5vw,2.2rem);line-height:1.21;letter-spacing:-.03em;margin:.7em 0 .42em}
h2{font-size:1.08rem;margin:0}p{margin:.3em 0 .7em}
section{display:grid;grid-template-columns:62px 1fr;gap:12px;padding:14px 0 7px;border-bottom:1px solid #d6e1de}
time{font-weight:bold;color:#087367;font-variant-numeric:tabular-nums}
article>p{color:#385767}aside{margin:18px 0 14px;padding:14px 17px;background:#eaf5f1;border-left:3px solid #007368}
aside p:last-child{margin-bottom:0}
html[lang=en] [lang=zh-Hant],html[lang=zh-Hant] [lang=en]{display:none}
@media(max-width:550px){main{margin:0}section{grid-template-columns:45px 1fr;gap:9px}nav{gap:9px}}
@page{size:A4;margin:14mm}
@media print{html[lang=en] body{font-size:11pt;line-height:1.35}html[lang=en] h1{font-size:20pt}html[lang=en] p{margin:.2em 0 .5em}body{font-size:11.5pt;line-height:1.46;background:white}main{border-top:none;margin:0;padding:0}nav{display:none}section,aside{break-inside:avoid}h1{margin-top:0;font-size:22pt}section{padding:10px 0 4px}}
</style>
<main>
<nav>
 <a href="four.html"><span lang="zh-Hant">互動展示</span><span lang="en">Demo</span></a>
 <a href="report.pdf"><span lang="zh-Hant">17 頁論文</span><span lang="en">Paper</span></a>
 <a href="poster.pdf"><span lang="zh-Hant">海報</span><span lang="en">Poster</span></a>
 <button id="switch">English</button>
</nav>
<article lang="zh-Hant">
<h1>四個向量能留住下一題的聲音嗎？</h1>
<p>三分鐘講解 · 從海報左上開始。互動頁使用封存的模型回答。</p>
<section><time>0:00</time><div><h2>先聽笑聲，再問打字聲</h2>
<p>兩段錄音都從笑聲開始，之後一段是打字，一段是引擎。先問有沒有笑聲，兩次都該答有。再問有沒有打字聲，就必須答一個有、一個沒有。兩段都答對才得分。</p></div></section>
<section><time>0:30</time><div><h2>首題正解和模型自己的預測是兩回事</h2>
<p>訓練時，讀取題的標註保持不變。只改它讀到哪一份記憶，追問就能從跟隨首題正解變成反向回答。在反向訓練下，兩個模型的追問仍有 @@q_same@@% 和 @@d_same@@% 重複自己對首題的預測。</p></div></section>
<section><time>1:00</time><div><h2>換兩個首題都沒用，換成當前題呢？</h2>
<p>打開<a href="four.html#knock-zh">敲門與拍手</a>。先問呼吸或笑聲，正解相反，Qwen 卻兩段都說沒有敲門。讓同一個寫入器直接看敲門這題，才答對兩段。只要兩個首題同答又失敗的比例超過當前提示失敗率，就能保證同答部分有淨增益。</p></div></section>
<section><time>1:30</time><div><h2>哪個效果在新錄音上也看得到？</h2>
<p>在<a href="four.html#confirmation-zh">首批 @@groups@@ 組</a>，只換 Cued 的寫入提示，Qwen 和 MiDashengLM 分別進步 @@q_gain@@ 和 @@d_gain@@ 點。兩個首題同答部分貢獻 @@q_inv@@ 和 @@d_inv@@ 點。換成<a href="four.html#replication-zh">另外 48 組</a>，這部分是 <b>@@q_newinv@@ 和 @@d_newinv@@ 點</b>。兩批都只有 Qwen 的同答貢獻明確為正。</p></div></section>
<section><time>2:00</time><div><h2>讓寫入器練習換題呢？</h2>
<p>維持 10,752 題次，各自選出 <a href="four.html#mixed-zh">@@q_train@@% 和 @@d_train@@% 的換題訓練</a>。用另外五個種子測這 48 組，換題成對答對率是 @@q_eP@@% 和 @@d_eP@@%。完全不看問題的 Fixed 則是 @@q_fxP@@% 和 @@d_fxP@@%。相對選出的配方，Fixed 都能保住原題。和只練原題的 Matched+ 比，Qwen 沒通過五點標準。</p></div></section>
<section><time>2:30</time><div><h2>自然錄音要分開看</h2>
<p>改為一段錄音答對兩個人寫的問題。用完整模型分數訓練、用標註選模，未通過雙模型檢驗。Lab 多用了 1,888 個人工答案。打開<a href="four.html#natural-zh">訓練穩健性</a>。同一批 100 段錄音，各自重訓十次後，Lab 相對原始 Matched 的下限為 @@q_lb@@ 和 @@d_lb@@ 點。保留一次訓練失敗，只有 MiDashengLM 過關。另做三十次的 Qwen 過關，仍用同一批錄音。</p></div></section>
<aside><b>現場補充</b>
<p>敲門例子是事後挑的。40 組上 Fixed 相對 Matched+ 的原題差 @@q_dm@@、@@d_dm@@ 點。可改<a href="four.html#mixture-zh">使用時的換題比例</a>。</p>
<p>換成訓練未見的 @@names@@ 個名稱，Wide 在 Qwen 從 @@q_frame@@% 提高到 @@q_un@@%。它找回了<a href="four.html#phone">電話聲</a>，也漏掉了<a href="four.html#cutlery">餐具碰撞</a>。</p></aside>
</article>
<article lang="en">
<h1>Will four vectors keep the sound we ask about next?</h1>
<p>Three-minute guide · Start at the top left of the poster. The demo replays saved predictions.</p>
<section><time>0:00</time><div><h2>Start with laughter, then ask about typing</h2>
<p>Both recordings start with a laugh. One continues with typing, the other with an engine. Is there laughter? Yes on both. Is there typing? Now we need a yes and a no. Both answers must be right to score.</p></div></section>
<section><time>0:30</time><div><h2>Separate the label from the prediction</h2>
<p>Keep the training label for every question. Change only which memory it reads. Replies can follow or invert the first label. Under Oppose, the two models still repeat their own initial prediction @@q_same@@% and @@d_same@@% of the time.</p></div></section>
<section><time>1:00</time><div><h2>What if two earlier cues lead to the same mistake?</h2>
<p>Open <a href="four.html#knock-en">knocking and applause</a>. Breathing and laughter have opposite labels. With either cue, Qwen denies hearing knocks twice. Give the same writer the knock question and both replies are right. If invariant failures exceed all current-cue errors, a net gain on invariant pairs is guaranteed.</p></div></section>
<section><time>1:30</time><div><h2>Does the cue effect replicate?</h2>
<p>On the <a href="four.html#confirmation-en">first @@groups@@ groups</a>, changing only the Cued writing question gains @@q_gain@@ and @@d_gain@@ points for Qwen and MiDashengLM. Invariant pairs contribute @@q_inv@@ and @@d_inv@@ points. On <a href="four.html#replication-en">48 more groups</a> they contribute <b>@@q_newinv@@ and @@d_newinv@@ points</b>. Only Qwen shows a clear invariant gain on both sets.</p></div></section>
<section><time>2:00</time><div><h2>Train the early writer to expect a change</h2>
<p>With 10,752 examples per fit, we select <a href="four.html#mixed-en">@@q_train@@% and @@d_train@@% cross-slot training</a>. Five other fits on 48 groups score @@q_eP@@% and @@d_eP@@% on follow-ups. Fixed sees no question and scores @@q_fxP@@% and @@d_fxP@@%. Both pass five-point retention against the selected writers. Against Matched+ alone, Qwen misses it.</p></div></section>
<section><time>2:30</time><div><h2>Keep the natural test separate</h2>
<p>Answer two human questions on one recording. Teacher scores with labelled development selection missed the joint criterion. Lab uses 1,888 extra human labels. Open <a href="four.html#natural-en">fit sensitivity</a>. With ten fresh fits per side on the same 100 files, lower limits against the original Matched writer are @@q_lb@@ and @@d_lb@@ points. We keep one failed fit. Only MiDashengLM passes. A separate thirty-fit Qwen check passes on the same files.</p></div></section>
<aside><b>For questions</b>
<p>We chose the knock example after scoring. On 40 groups, Fixed changes original accuracy by @@q_dm@@ and @@d_dm@@ points vs. Matched+. Vary the <a href="four.html#mixture-en">mix at use time</a>.</p>
<p>For @@names@@ withheld names, Wide takes Qwen from @@q_frame@@% to @@q_un@@%. It recovers <a href="four.html#phone-en">a phone</a> but misses <a href="four.html#cutlery-en">clinking cutlery</a>.</p></aside>
</article>
<footer>Multimodal AI Final Project &nbsp;·&nbsp; When to Bind a Question to Audio Memory</footer>
</main>
<script>
const sw=document.getElementById('switch');
sw.onclick=()=>{const en=document.documentElement.lang==='en';document.documentElement.lang=en?'zh-Hant':'en';sw.textContent=en?'English':'中文'};
</script>
</html>
