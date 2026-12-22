#import "@preview/peace-of-posters:0.6.0" as pop

#let title = "When to Bind a Question to Audio Memory"
#let authors = ("Jian-Bin Wu", "Yu-Syuan Lee", "Cheng-Hsien Hsieh")
#set document(title: title, author: authors)
#set page("a0", margin: 10mm)
#let navy = rgb("#191747")
#let ink = rgb("#18243b")
#let slate = rgb("#485971")
#let blue = rgb("#225eae")
#let teal = rgb("#006e61")
#let mint = rgb("#94f1d2")
#let violet = rgb("#754298")
#let rust = rgb("#b54123")
#let pale = rgb("#eff3f9")
#let rule = rgb("#c6d1df")
#let gap = 23pt
#let body-size = 26pt
#set text(font: "DejaVu Sans", size: body-size, fill: ink, lang: "en")
#set par(leading: .42em, spacing: .62em)
#set block(spacing: 17pt)
#pop.set-poster-layout(pop.layout-a0 + (heading-size: 41pt, body-size: body-size, spacing: gap))
#pop.set-theme(pop.uni-fr + (
  heading-box-args: (width: 100%, fill: navy, inset: (x: 23pt, y: 15pt)),
  title-box-args: (width: 100%, fill: navy, inset: (x: 38pt, y: 28pt)),
  body-box-args: (width: 100%, stroke: 1.5pt + rule, inset: 23pt),
))
#let bold(c, x) = text(fill: c, weight: "bold", x)
#let section(num, name, body) = pop.column-box(heading: [#bold(mint,num) #h(10pt) *#name*], body)
#let sub(x) = block(above: 20pt, below: 10pt, text(size: 31pt, weight: "bold", fill: navy, x))
#let note(x) = block(text(size: 23pt, fill: slate, x))
#let panel(x, bg: pale) = block(width: 100%, fill: bg, inset: 16pt, x)
#let tab(cols, ..cells) = {
  set text(size: 24pt)
  table(columns: cols, align: (x,y) => if x == 0 {left+horizon} else {center+horizon},
    stroke: (x,y) => (bottom: 1pt + rule), inset: (x: 9pt,y: 9pt),
    fill: (x,y) => if y == 0 {pale}, ..cells)
}
// Normalized excerpt envelopes from code/final_event_k4/paper/four/session.py.
#let laugh = (0, 0, 0, 0, 0, 0, 0, 11, 66, 106, 129, 145, 154, 152, 149, 163, 202, 175, 163, 91, 91, 89, 88, 83, 77, 81, 78, 71, 76, 69, 73, 76, 203, 225, 126, 60, 51, 56, 86, 80, 120, 255, 253, 154, 61, 51, 44, 44, 41, 36, 169, 103, 41, 35, 38, 40, 36, 34, 207, 237, 76, 52, 38, 30, 28, 28, 25, 62, 200, 229, 197, 52, 42, 29, 22, 18, 15, 13, 103, 194, 163, 51, 48, 44, 37, 29, 23, 18, 15, 119, 133, 56, 26, 22, 24, 27, 21, 10, 10, 38, 116, 106, 36, 25, 14, 9, 9, 8, 7, 10, 92, 135, 157, 173, 164, 162, 156, 138, 146, 123, 135, 87, 64, 51, 46, 58, 38, 51, 35, 28, 22, 24, 21, 18, 20, 0, 0, 0, 0, 0, 0, 0)
#let knock = (0, 0, 0, 0, 0, 0, 41, 253, 157, 114, 116, 86, 87, 78, 64, 54, 47, 36, 36, 35, 34, 33, 233, 175, 143, 114, 95, 88, 78, 67, 54, 45, 38, 30, 33, 37, 242, 169, 143, 115, 89, 85, 76, 68, 62, 50, 35, 36, 33, 36, 36, 44, 255, 210, 157, 116, 108, 94, 83, 72, 59, 52, 46, 33, 29, 17, 8, 3, 0, 0, 0, 0, 0, 0)
#let clap = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 5, 7, 7, 194, 255, 194, 139, 100, 76, 55, 40, 31, 23, 16, 12, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
#let trace(data,c) = layout(size => {
  let step = size.width / data.len()
  block(width: 100%, height: 76pt, {
    place(horizon, line(length: 100%, stroke: 1pt+c))
    for (i,v) in data.enumerate() {
      place(left+horizon, dx: i*step, rect(width: .85*step, height: v/255*76pt, fill: c))
    }
  })
})
#let node(c, x, dark: false) = block(width: 100%, inset: 12pt,
  fill: if dark {c} else {c.lighten(89%)}, text(fill: if dark {white} else {c}, x))
#let branch(c, name, cue, op) = [
  #node(c, dark: true)[*#name*]
  #node(c)[#cue \ ↓ \ #op]
  #for i in range(4) {box(width: 16pt, height: 31pt, fill: c); h(6pt)}
]
#let project = "https://github.com/JianBin0218/mai-final"
#pop.title-box(
  [*#title*], logo: link(project,image("poster-qr.svg",width: 210pt)), text-relative-width: 90%, spacing: .5%,
  title-size: 81pt, subtitle-size: 30pt, authors-size: 39pt, institutes-size: 29pt,
  authors: [Jian-Bin Wu¹   ·   Yu-Syuan Lee¹   ·   Cheng-Hsien Hsieh¹],
  institutes: [¹ Department of Computer Science & Information Engineering, National Taiwan University],
  keywords-size: 27pt, keywords: bold(mint,[GROUP 29    /    MULTIMODAL ARTIFICIAL INTELLIGENCE    /    FALL 2026 FINAL PROJECT]),
)

#let left-col = stack(spacing: gap,
section("01","Introduction")[
  *Can a voice assistant answer a new question after it discards the recording?* A writer can save space by keeping the audio features most relevant to the first question. A listener who asks about a different sound may need precisely what the writer discarded.

  #sub[Three questions about reusable memory]
  + Does the first question bias later answers?
  + Can changing the writer’s question correct a mistake even when two earlier questions led to the same answer?
  + Can we store audio before any question arrives and still answer the original question accurately?

  We vary the writing question and training pairs separately on controlled recordings. We compare three ways to store four vectors per clip. We then test transfer to unfamiliar sound names and natural recordings.
],
section("02","Problem formulation")[
  Two clips begin with the same laugh. Only A contains a knock. We always ask the reader *“Did anyone knock?”* and change only the question shown to the writer.

  #panel[
    #set text(size: 24pt)
    #grid(columns: (auto, 1.6fr, 1fr, auto), gutter: 12pt, align: center+horizon,
      [], [*Shared laughter*], [*Second event*], [],
      [*A*], trace(laugh,slate), trace(knock,teal), bold(teal,[Four knocks]),
      [*B*], trace(laugh,slate), trace(clap,rust), bold(rust,[One clap]))
  ]
  #tab((1fr,auto,auto,auto),
    [*Writing question*],[*Truth A / B*],[*Knock in A?*],[*Knock in B?*],
    [Laughing?],[Yes / Yes],bold(rust,[No ×]),[No ✓],
    [Breathing?],[No / No],bold(rust,[No ×]),[No ✓],
    [Knocking?],[Yes / No],bold(teal,[Yes ✓]),[No ✓])
  #note[*Fig. 1*  Qwen2-Audio with Cued, selected after scoring. Excerpts are normalized separately. Knock by Paul Sinnett, Freesound 413742 (CC BY 3.0). Laugh and clap are CC0.]

  #grid(columns: (1fr,1fr), align: center,
    [#bold(blue,[Early binding]) \ $hat(y) = R(W(x,q_0), q)$],
    [#bold(teal,[Question-independent storage]) \ $hat(y) = R(W(x), q)$])
  The writer $W$ stores audio $x$ with or without the initial question $q_0$. The frozen reader $R$ sees only the four stored vectors and the current question $q$. It never sees previous answers.
],
section("03","How we write four vectors")[
  #block[
    #set align(center)
    #set text(size: 24pt)
    #set block(spacing: 10pt)
    #node(navy)[*Audio → frozen encoder and projection → $T times D$ acoustic frames*]
    #grid(columns: (1fr,1fr,1fr), gutter: 12pt,
      branch(slate,[LM writer],[Initial question],[Frozen LM + \ learned queries]),
      branch(blue,[Cued],[Initial question],[Question-guided \ attention pooling]),
      branch(teal,[Fixed (ours)],[Audio only],[Four learned \ attention queries]))
    #node(navy)[*Store $4 times D$ BF16 values*  ·  Discard the remaining frames]
    #node(navy,dark:true)[Four vectors + current question → *Frozen reader* → Yes / No]
  ]
  #note[*Fig. 2*  Each path writes one record. We freeze both backbones. Cued and Fixed pool compressed frames and need no language model at write time.]

  #sub[What changes between Cued and Fixed?]
  Following prior work on attention pooling and learned audio queries [1, 2], we score each frame $z_t$ with four queries $c_j$. We first project frames onto principal components, standardize them and quantize each coefficient to four bits.
  $ a_(j t) = "softmax"_t (c_j^⊤ z_t + b_(j t)), quad v_j = sum_t a_(j t) z_t $
  The bias $b_(j t)$ favors the $j$th quarter of the clip. We restore the scale and basis of each pooled vector $v_j$, then apply a learned gain and offset. #bold(blue,[Cued]) derives the queries from the question. #bold(teal,[Fixed]) learns the same four queries for every clip.
],
section("04","Experimental setup")[
  #grid(columns: (1fr,1fr), gutter: 22pt, align: horizon,
    [#tab((1fr,auto,auto),[ *Slot 1 ↓* ],[*Knock*],[*Clap*],
      [*Laugh*],[A],[B],[*Breathe*],[C],[D])],
    [*Fig. 3*  Four source sounds form a quartet. Each clip has two 5 s slots separated by 250 ms. Moving across a row changes only the second sound.])
  *Paired accuracy* requires both answers to be correct. We score the original question ($M$) and a follow-up about the other slot ($P$) in both yes/no option orders. Always answering “yes” earns zero pairs.
  #tab((auto,1fr),
    [*Main comparison*],[*Equal training exposure*],
    [Frozen readers],[Qwen2-Audio [3] and MiDashengLM [4]],
    [Training per fit],[1,344 mixtures · 10,752 examples · 448 updates],
    [Held-out test],[48 FSD50K quartets [5] · 192 sources · 5 fits],
    [Uncertainty],[20,000 bootstrap draws over quartets and fits])
  We require the lower 95% confidence limits to show a follow-up gain, original accuracy within 5 percentage points (pp) of the reference or better, and single follow-up accuracy above 50%.
])

// Paired test means from four_query/mix_study.md, ordered by cross-slot share.
#let qwen = ((73.85,6.74),(71.30,7.15),(70.21,7.58),(66.43,8.96),(56.33,25.10),(39.32,45.16),(22.16,36.89))
#let dash = ((67.73,6.58),(68.57,6.18),(65.13,6.63),(62.40,7.16),(46.07,8.36),(27.84,8.59),(8.78,8.36))
#let trade(name, data, fixed) = layout(size => {
  let w = size.width - 76pt
  let h = 164pt
  let x(a) = 48pt + w*a/80
  let y(a) = 53pt + h*(1-a/80)
  set text(size: 21pt)
  block(width:100%,height:260pt,{
    place(top+center, bold(navy,name))
    let edge = x(data.first().first()-5)
    place(dx:edge,dy:y(80),rect(width:x(80)-edge,height:h,fill:rgb("#ddf4ed")))
    for t in (0,40,80) {
      place(dx:x(0),dy:y(t),line(length:w,stroke:1.5pt+rule))
      place(dx:0pt,dy:y(t)-8pt, str(t))
      place(dx:x(t)-11pt,dy:y(0)+14pt,str(t))
    }
    place(dx:x(0),dy:y(80),line(end:(0pt,h),stroke:1.5pt+rule))
    for (i,p) in data.enumerate() {
      let (a,b) = p
      if i > 0 {
        let (u,v) = data.at(i - 1)
        place(line(start:(x(u),y(v)),end:(x(a),y(b)),stroke:3pt+slate))
      }
      place(dx:x(a)-6pt,dy:y(b)-6pt,circle(radius:6pt,fill:slate))
    }
    place(dx:x(fixed)-14pt,dy:y(fixed)-12pt,text(size:32pt,fill:teal)[★])
    place(dx:x(fixed)-97pt,dy:y(fixed)-9pt,bold(teal,[Fixed]))
    let (a,b) = data.last()
    place(dx:x(a)-18pt,dy:y(b)-31pt,[100%])
    place(dx:x(data.first().first())-17pt,dy:y(data.first().last())-34pt,[0%])
  })
})
#let metric(n,c) = grid(columns:(1fr,92pt),align:horizon+right,gutter:8pt,
  block(width:100%,height:16pt,fill:pale,align(left,rect(width:n*1%,height:16pt,fill:c))),
  bold(c,str(n)))
#let gain(n,ci) = panel(bg:rgb("#e1f5ee"))[
  #set align(center)
  #text(size:41pt,weight:"bold",fill:teal)[+#n pp] \
  #text(size:23pt)[95% CI #ci]
]
#let bias(a,b) = grid(columns:(100pt,1fr,1fr,100pt),align:center+horizon,
  bold(rust,[−#b]),align(right,rect(width:b*1.35%,height:21pt,fill:rust)),
  align(left,rect(width:a*1.35%,height:21pt,fill:blue)),bold(blue,[+#a]))
#let right-col = stack(spacing:gap,
section("05","Main results")[
  *Fixed answered over 72% of follow-up pairs correctly on both readers.* On development data, we chose the LM writer with the best follow-up score within 5 pp of the original-only baseline on the original task.

  #block[
    #set text(size:25pt)
    #grid(columns:(1fr,1fr,1fr),column-gutter:24pt,row-gutter:15pt,align:horizon,
      [*Paired accuracy (%)*],[*Qwen2-Audio*],[*MiDashengLM*],
      bold(slate,[Selected LM]),metric(8.96,slate),metric(6.58,slate),
      bold(blue,[Cued]),metric(30.47,blue),metric(65.23,blue),
      bold(teal,[Fixed]),metric(72.24,teal),metric(72.86,teal),
      [*Fixed − selected LM*],gain("63.28","[57.59, 69.01]"),gain("66.29","[60.16, 72.41]"))
  ]
  #note[*Fig. 4*  Follow-up accuracy on 48 held-out quartets. Bars span 0–100%. Cued shares the Fixed readout in a post hoc comparison.]
  #tab((1fr,auto,auto,auto),
    [*Original accuracy (%)*],[*Selected LM*],[*Cued*],[*Fixed*],
    [Qwen2-Audio],[66.43],[65.03],bold(teal,[72.24]),
    [MiDashengLM],[67.73],[70.49],bold(teal,[72.86]))
  Fixed uses the same record for either writing question, so $M$ and $P$ coincide. Both readers met all three criteria against the selected LM writer. Against the original-only writer, Qwen’s change in $M$ was −1.61 pp (95% CI −5.73 to +2.58), leaving retention uncertain.
],
section("06","Analysis and ablations")[
  #sub[Can training reverse the bias?]
  We paired training questions with matching or opposite answers. Positive scores mean later answers follow the first correct answer. Negative scores mean they reverse it.
  #block[
    #set text(size:24pt)
    #grid(columns:(245pt,1fr),gutter:14pt,align:horizon,
      [*Signed tracking*],grid(columns:(1fr,1fr),align:center,bold(rust,[Opposite labels]),bold(blue,[Same labels])),
      [Qwen2-Audio],bias(65.5,59.6),[MiDashengLM],bias(66.6,39.9))
  ]
  #note[*Fig. 5*  Training reverses the direction of tracking. Both perfect following and perfect reversal yield 50% single accuracy on balanced trials.]

  #sub[What if both earlier questions gave the same reply?]
  Across six Cued fits, we changed only the writing question. When opposite truths gave identical replies (Fig. 1), the current cue helped Qwen. The MiDashengLM interval includes zero.
  #tab((1fr,auto,auto),
    [*Net gain (pp)*],[*Qwen2-Audio*],[*MiDashengLM*],
    [All trials],[+34.85],[+5.18],
    [Same-reply contribution],bold(blue,[+18.62]),[+1.19],
    [95% CI for contribution],[14.43 to 23.11],[−0.72 to 3.52])
  #note[Both rows use all trials across the same 48 quartets as the denominator.]

  #sub[Can early writers learn to handle new questions?]
  We varied the share of training quartets where the writer saw a question about the other sound. Qwen traded original accuracy for better follow-ups. MiDashengLM stayed below 9% on follow-ups.
  #grid(columns:(1fr,1fr),gutter:30pt,trade([Qwen2-Audio],qwen,72.24),trade([MiDashengLM],dash,72.86))
  #note[*Fig. 6*  Original accuracy (horizontal) vs. follow-up accuracy (vertical), both in %. Lines connect seven training shares from 0 to 100%. Shading marks original scores within 5 pp of the 0% baseline or higher. Development selected 25% for Qwen and 0% for MiDashengLM.]
],
section("07","Generalization and storage")[
  *Unseen names.* We tested 31 sound names withheld from writer training on 80 new quartets. #bold(violet,[Wide]) reuses Fixed weights to pool full-width features directly into four vectors.
  #tab((1fr,auto,auto,auto),
    [*Paired accuracy*],[*Fixed*],[*Wide*],[*Frames → storage*],
    [Qwen2-Audio],[33.92%],bold(violet,[40.48%]),[256 → 32 KiB],
    [MiDashengLM],[61.11%],bold(violet,[62.73%]),[51 → 28 KiB])
  *Natural recordings.* We adapted Wide with human labels and evaluated 400 Clotho-AQA questions [6] on 100 recordings. Each pair now asks two questions with opposite answers about one clip.
  #tab((1fr,auto,auto),
    [*Ten new fits*],[*Paired accuracy*],[*All criteria met?*],
    [Qwen2-Audio],[60.14%],[No],
    [MiDashengLM],[75.11%],[Yes])
  Tests included text-only and swapped-audio controls. Qwen passed in a separate 30-fit study on the same files despite one failed fit.
],
section("08","Conclusion")[
  #bold(teal,[When the next question is unknown, store audio first.]) Four learned queries preserved evidence for follow-ups across both readers. Both use Qwen-family decoders, and the controlled mixtures separate sounds in time. Results on natural audio depend on adaptation and training stability.
])
#grid(columns:(1fr,1fr),gutter:gap,left-col,right-col)

#pop.bottom-box[
  #set text(size: 21pt)
  #grid(columns:(1fr,1fr,1fr),gutter:26pt,
    [#bold(mint,[SELECTED REFERENCES]) \
     [1] Okabe et al. Attentive Statistics Pooling, 2018. \
     [2] Tang et al. SALMONN, ICLR 2024.],
    [[3] Chu et al. Qwen2-Audio Technical Report, 2024. \
     [4] Dinkel et al. MiDashengLM, 2025. \
     [5] Fonseca et al. FSD50K, TASLP 2022.],
    [[6] Lipping et al. Clotho-AQA, EUSIPCO 2022. \
     #bold(mint,[PAPER, CODE AND DEMO  /  QR ABOVE]) \
     #link(project)[github.com/JianBin0218/mai-final]])
]
