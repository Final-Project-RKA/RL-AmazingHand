// Istilah asing dicetak miring otomatis. Tambah istilah baru di daftar ini.
#let istilah = ("augmented random search", "proximal policy optimization", "proxy hard", "proxy v3", "speed-robust", "robust", "gentle", "reinforcement learning", "residual policy learning", "residual policy", "residual block", "central pattern generator", "sim-to-real", "transfer", "gap", "learning rate", "backlash", "deadlock", "seed", "reward", "hacking", "trap", "policy gradient", "policy", "noise", "steady-state error", "error bar", "error", "delay", "rate limit", "dead band", "heading", "state-dependent exploration", "white noise", "pink noise", "off-policy", "humanoid", "gear", "log", "confidence interval", "checkpoint", "hyperparameter", "baseline", "step", "timestep", "substep", "random key", "random seed", "random search", "random direction", "direction", "clock", "proxy", "hidden layer", "layer", "actor", "critic", "skip connection", "shortcut", "identity mapping", "output", "input", "action scale", "action range", "action", "state space", "state", "sweep", "effective range", "command range", "domain randomization", "drag penalty", "posture penalty", "gradient sensitivity", "gradient norm", "permutation importance", "ablation study", "ablation", "from scratch", "online", "feedback", "center of mass", "degrees of freedom", "tuning", "neural network", "benchmark", "quadruped", "legged robot", "discount factor", "environment", "weight perturbation", "perturbation", "update", "gain", "exploration", "deep", "value function", "advantage", "generalized advantage estimation", "behaviour cloning", "bootstrap", "armature", "finger-lift", "evolution strategies", "open-loop", "curriculum", "entropy", "training", "gait", "prior", "clip", "body", "head").sorted(key: t => -t.len())
#let miring(isi) = { show regex("(?i)\\b(" + istilah.join("|") + ")\\b"): emph; isi }
// Tata letak satu kolom bergaya naskah Elsevier, seluruhnya hitam putih.
#let naskah(judul: [], penulis: (), afiliasi: [], abstrak: [], kata-kunci: (), pendek: "", penulis-pendek: "", isi) = {
  set document(title: pendek, author: penulis)
  set page(paper: "a4", margin: (x: 2.1cm, top: 2.3cm, bottom: 2.2cm),
    header: context if counter(page).get().first() > 1 { set text(8.5pt); align(center, emph(pendek)) },
    footer: context { set text(8.5pt); line(length: 100%, stroke: .4pt); v(-2pt); grid(columns: (1fr, auto), emph(penulis-pendek), [Halaman #counter(page).display() dari #counter(page).final().first()]) })
  set text(font: ("STIX Two Text", "Liberation Serif"), size: 10pt, lang: "id", hyphenate: true, fill: black)
  show math.equation: set text(font: ("STIX Two Math", "New Computer Modern Math"))
  set par(justify: true, leading: .62em, spacing: .62em, first-line-indent: 1.3em)
  set heading(numbering: "1.1.1.", supplement: [Bagian])
  show heading: it => { show emph: e => e.body; set text(10pt); set par(first-line-indent: 0pt); block(above: if it.level == 1 { 1.7em } else { 1.25em }, below: .7em, sticky: true, {
    let t = if it.numbering != none [#counter(heading).display(it.numbering)#h(.5em)#it.body] else { it.body }
    if it.level == 1 { text(11.5pt, weight: "bold", t) } else if it.level == 2 { text(weight: "bold", style: "italic", t) } else { text(weight: "regular", style: "italic", t) } }) }
  set math.equation(numbering: "(1)", supplement: [Persamaan])
  show math.equation.where(block: true): set block(above: 1em, below: 1em)
  set enum(indent: 1em, spacing: .6em); set list(indent: 1em, spacing: .6em)
  set figure(gap: .8em, placement: none)
  show figure: set block(breakable: false, above: 1.5em, below: 1.5em)
  set place(clearance: 1.6em)
  show figure.where(kind: image): set figure(supplement: [Gambar])
  show figure.where(kind: table): set figure(supplement: [Tabel])
  show figure.where(kind: table): set figure.caption(position: top)
  show figure.caption: it => { set text(8.8pt); set par(first-line-indent: 0pt, leading: .55em); block(width: 100%, align(if it.kind == table or measure(it.body).width > 15cm { left } else { center }, [*#it.supplement #context it.counter.display(it.numbering).* #it.body])) }
  set table(stroke: none, inset: (x: 4pt, y: 3.2pt))
  show table: set text(8.6pt)
  show table: set par(justify: false, leading: .5em, first-line-indent: 0pt)
  set image(alt: none)
  show link: set text(fill: black)
  set bibliography(style: "elsevier-with-titles", title: [Referensi])
  show bibliography: set text(8.8pt)
  show bibliography: it => { show emph: e => e.body; it }

  // Halaman judul
  { set par(first-line-indent: 0pt, justify: false)
    text(16.5pt, judul); v(.5em)
    text(11pt, penulis.map(p => [#p#super[a]]).join([, ], last: [ dan ])); v(.1em)
    text(8.8pt, style: "italic", [#super[a]#afiliasi]); v(.6em) }
  line(length: 100%, stroke: .5pt)
  { set par(first-line-indent: 0pt)
    let kepala(t) = text(8.8pt, tracking: .18em, upper(t))
    grid(columns: (27%, 1fr), column-gutter: 1.6em,
      { set par(justify: false); set text(8.8pt); kepala("Info artikel"); v(-.3em); line(length: 100%, stroke: .4pt); emph[Kata kunci:]; linebreak(); kata-kunci.join(linebreak()) },
      { kepala("Abstrak"); v(-.3em); line(length: 100%, stroke: .4pt); text(9.2pt, miring(abstrak)) })
    v(.2em); line(length: 100%, stroke: .5pt)}
  v(.4em)
  miring(isi)
}
#let tabel(kolom, kepala, ..isi, rata: left, garis: (), catatan: none, teks: auto) = {
  let t = table(columns: kolom, align: if type(rata) == array { rata } else { (x, y) => (if x == 0 { left } else { rata }) + horizon },
    table.hline(stroke: .9pt), table.header(..kepala.map(k => strong(k))), table.hline(stroke: .5pt), ..isi, table.hline(stroke: .9pt))
  if catatan == none { t } else { stack(spacing: .55em, t, align(left, text(8pt, catatan))) }
}
