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
<p>三分鐘現場講解卡 · 先看海報，再開互動頁。所有答案來自封存的模型輸出。</p>
<section><time>0:00</time><div><h2>兩段錄音都從同一段笑聲開始</h2>
<p>看海報左上。後半段一段是打字，一段是引擎。先問有沒有笑聲，兩次都應該答有。再問有沒有打字聲，現在必須答一個有、一個沒有。兩段都答對，這一對才算成功。</p></div></section>
<section><time>0:30</time><div><h2>先分清楚正解和模型預測</h2>
<p>先問笑聲，Qwen 兩次都說有打字聲。改問火車，兩次都否認。改變訓練配對，可以讓追問答案跟首題正解相反。但在 Oppose 下，追問仍有 @@q_same@@% 和 @@d_same@@% 跟模型自己的首題預測相同。</p></div></section>
<section><time>1:00</time><div><h2>怎麼讓第一題不再左右追問？</h2>
<p>只要記憶和讀取都不接收第一題，首題就無法改變追問。在平衡測試中，原題與換題的成對率相等，但可能都很低。我們要求原題差距的 95% 區間下限至少為 −5 個百分點。</p></div></section>
<section><time>1:30</time><div><h2>指海報中間三條路徑</h2>
<p>Matched 寫入時已看過首題。Cued 每次用當前問題重新挑聲音。Fixed 在提問前就把錄音存成四個向量，佔 32 或 28 KiB。每題只呼叫模型一次。</p></div></section>
<section><time>2:00</time><div><h2>看上下兩組長條</h2>
<p>用 @@groups@@ 組新聲源、熟悉的名稱，換整套系統後，Qwen 換題成對率從 <b>@@q_old@@% 到 @@q_p@@%</b>，MiDashengLM 從 <b>@@d_old@@% 到 @@d_p@@%</b>。原題分別改變 @@q_dm@@ 和 @@d_dm@@ 個百分點。六次訓練分開作答，再平均成績。</p></div></section>
<section><time>2:30</time><div><h2>讓觀眾比較一得一失</h2>
<p>先按「只換首題」。再看兩個事後挑的例子。Qwen 恢復完整特徵後，答對了<a href="four.html#phone">電話與鼓</a>，卻漏掉<a href="four.html#cutlery">餐具碰撞</a>。六個種子、兩種選項順序都一樣。用另外 1,888 題的人工答案訓練後，在 100 段新錄音上，兩題都答對的比例是 @@q_lab@@% 和 @@d_lab@@%。兩個模型都通過原題保留門檻。</p></div></section>
<aside><b>常見追問</b>
<p>有沒有多給訓練資料？有。額外用了 841 個 ESC-50 原始聲源。論文附錄 F 比較相同更新次數下的重複訓練和新增聲源。</p>
<p>另 @@held@@ 組用訓練沒用過的 @@names@@ 種名稱。Wide 讓 Qwen 從 @@q_frame@@% 到 @@q_un@@%，MiDashengLM 從 @@d_frame@@% 到 @@d_un@@%。Qwen 只換打分得 @@q_keys@@%，只換被加權的特徵得 @@q_values@@%。</p></aside>
</article>
<article lang="en">
<h1>Will four vectors keep the sound we ask about next?</h1>
<p>Three-minute guide · Start at the poster, then open the demo. All answers are saved predictions.</p>
<section><time>0:00</time><div><h2>Listen for a change</h2><p>The same laugh opens both recordings. One continues with typing, the other with an engine. Is there laughter? Yes on both. Is there typing? We now need a yes and a no. Both answers must be correct for credit.</p></div></section>
<section><time>0:30</time><div><h2>Separate the label from the prediction</h2><p>Ask about laughter first and Qwen reports typing twice. Ask about a train and it denies typing twice. Changing training pairs can reverse how replies track the first question’s correct label. Under Oppose, follow-ups still match the model’s original prediction @@q_same@@% and @@d_same@@% of the time.</p></div></section>
<section><time>1:00</time><div><h2>Remove the first question</h2><p>With no access to the first question, both paired rates coincide on this balanced test. Both could be low. We require the lower end of the 95% interval for the change on original pairs to be at least −5 points.</p></div></section>
<section><time>1:30</time><div><h2>Trace the three paths</h2><p>Matched already saw the first question. Cued scans the file for each request. Fixed learns four rules for pooling the recording before questions arrive. The four vectors take 32 or 28 KiB. Reading them takes one model call.</p></div></section>
<section><time>2:00</time><div><h2>Read both rows of bars</h2><p>On @@groups@@ new source groups with familiar names, changing systems raised new paired accuracy from <b>@@q_old@@% to @@q_p@@%</b> on Qwen and <b>@@d_old@@% to @@d_p@@%</b> on MiDashengLM. Original performance changed by @@q_dm@@ and @@d_dm@@ points. We averaged six separate fits.</p></div></section>
<section><time>2:30</time><div><h2>Show a gain and a loss</h2><p>Flip the first question. Then open two examples chosen after scoring. With full features, Qwen distinguishes <a href="four.html#phone-en">a phone from a drum</a> but misses <a href="four.html#cutlery-en">clinking cutlery</a> across all six fits and both orders. After training on 1,888 human answers, both readers meet the five-point margin on 100 new recordings. Paired accuracy reaches @@q_lab@@% on Qwen and @@d_lab@@% on MiDashengLM.</p></div></section>
<aside><b>Two likely questions</b>
<p>More training audio? Yes. We added 841 ESC-50 sources. Appendix F compares them to repeated training for the same update count.</p>
<p>Names held out of fitting? On @@held@@ new quartets with @@names@@ such names, Wide takes Qwen from @@q_frame@@% to @@q_un@@% and MiDashengLM from @@d_frame@@% to @@d_un@@%. For Qwen, changing just the scores gives @@q_keys@@%. Restoring just the pooled features gives @@q_values@@%.</p></aside>
</article>
<footer>Multimodal AI Final Project &nbsp;·&nbsp; When to Bind a Question to Audio Memory</footer>
</main>
<script>
const sw=document.getElementById('switch');
sw.onclick=()=>{const en=document.documentElement.lang==='en';document.documentElement.lang=en?'zh-Hant':'en';sw.textContent=en?'English':'中文'};
</script>
</html>
