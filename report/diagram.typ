// Seluruh diagram alir dan arsitektur, garis hitam dengan isian abu-abu muda.
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge
#import fletcher.shapes: diamond, pill, rect as kotak, circle as bulat
#let abu = luma(228)
#let abu2 = luma(196)
#let gaya = (node-stroke: .6pt, edge-stroke: .6pt, node-inset: 5pt, edge-corner-radius: none, mark-scale: 75%)
#let t(b, u: 8.2pt) = { set text(u); set par(justify: false, leading: .45em, first-line-indent: 0pt); set text(hyphenate: false); align(center + horizon, b) }
#let P(pos, b, nama, w: 41mm, ..a) = node(pos, t(b), name: nama, width: w, shape: kotak, ..a)
#let A(pos, b, nama, w: 41mm) = node(pos, t(b), name: nama, width: w, shape: pill, fill: abu)
#let D(pos, b, nama, w: 24mm, h: 8.6mm) = node(pos, t(b), name: nama, width: w, height: h, shape: diamond, inset: 0pt)
#let s(n, dx) = (rel: (dx, 0mm), to: n)  // titik belok di samping simpul
#let l(b) = text(8pt, b)
#let pn = "-|>"

#let alur = diagram(..gaya, spacing: (10mm, 8mm),
  A((0,0), [Mulai: spesifikasi tangan AmazingHand], <a>), P((1,0), [Pemodelan MuJoCo dan environment HandEnv], <b>), P((2,0), [Baseline: tuning CPG, pemeriksaan Q-learning], <c>),
  P((2,1), [Pembelajaran pada simulasi ideal: ARS dan PPO], <d>), P((1,1), [Pengujian pada tangan nyata], <e>), D((0,1), [Berjalan?], <f>),
  P((0,2), [Pengukuran perangkat: massa, delay, laju, backlash, gain], <g>), P((1,2), [Kondisi proxy dan ablation study A1 sampai D1], <h>), P((2,2), [HandEnv v3: awal tenang, gesekan, sensor poros], <i>),
  P((2,3), [Gait prior: ARS residual dan PPO dengan behaviour cloning], <j>), P((1,3), [Evaluasi empat kondisi, sweep backlash dan skala, analisis XAI], <k>), A((0,3), [Selesai: prosedur pemilihan action scale], <l>),
  edge(<a>,<b>,pn), edge(<b>,<c>,pn), edge(<c>,<d>,pn), edge(<d>,<e>,pn), edge(<e>,<f>,pn), edge(<f>,<g>,pn, l[tidak], label-side: left), edge(<f>,s(<f>, -26mm),s(<l>, -26mm),<l>,pn, l[ya], label-pos: 6%, label-side: right), edge(<g>,<h>,pn), edge(<h>,<i>,pn), edge(<i>,<j>,pn), edge(<j>,<k>,pn), edge(<k>,<l>,pn))

#let lingkungan = diagram(..gaya, spacing: (6.5mm, 9mm),
  node((0,1), t[Policy\ $pi(bold(s)_t)$, 50 Hz], name: <p>, width: 22mm, height: 12mm, fill: abu), node((1,1), [$+$], name: <s>, shape: bulat, inset: 2pt),
  node((2,1), t[Delay\ 0 sampai 3 step], name: <d>, width: 25mm, height: 12mm), node((3,1), t[Rate limit\ $plus.minus v_max$ per step], name: <l>, width: 25mm, height: 12mm), node((4,1), t[Backlash\ dead band $b$], name: <c>, width: 22mm, height: 12mm),
  node((5,1), t[MuJoCo MJX\ 10 substep 2 ms], name: <m>, width: 29mm, height: 12mm),
  node((1,0), t[Gait prior CPG\ (opsional)], name: <g>, width: 25mm, height: 12mm), node((3,0), t[Domain randomization: backlash, laju, delay, $k_p$, massa, gesekan], name: <r>, width: 43mm, height: 12mm), node((5,0), t[Reward $r_t$ dan pemeriksaan jatuh], name: <i>, width: 29mm, height: 12mm),
  node((3,2), t[Observasi $bold(s)_(t+1)$\ 34 atau 36 nilai], name: <o>, width: 34mm, height: 12mm), node((5,2), t[Sensor: IMU, sudut, gaya servo], name: <n>, width: 29mm, height: 12mm),
  edge(<p>,<s>,pn, l[$bold(a)_t$], label-sep: 1pt), edge(<g>,<s>,pn), edge(<s>,<d>,pn), edge(<d>,<l>,pn), edge(<l>,<c>,pn), edge(<c>,<m>,pn), edge(<m>,<i>,pn), edge(<m>,<n>,pn), edge(<n>,<o>,pn), edge(<o>,<p>,pn, corner: right),
  edge(<r>,<l>,"--|>"), edge(<r>,<d>,"--|>", corner: left), edge(<r>,<c>,"--|>", corner: right),
  node(enclose: (<d>,<l>,<c>), stroke: (dash: "dashed", thickness: .5pt), inset: 5pt, shape: kotak))

#let episode = diagram(..gaya, spacing: (14mm, 4.2mm),
  A((0,0), [Mulai episode: reset], <a>, w: 58mm), P((0,1), [Undi parameter domain: backlash, delay, laju, $k_p$, massa, gesekan, center of mass, gaya], <b>, w: 58mm), P((0,2), [Beri noise awal pada kecepatan badan dan target servo], <c>, w: 58mm), P((0,3), [Tahan pose berdiri 10 step (0,2 s)], <d>, w: 58mm), P((0,4), [Bentuk observasi awal pada $t=0$], <e>, w: 58mm),
  P((1,0), [Hitung action policy dan clip ke $[-1,1]$], <f>, w: 58mm), P((1,1), [Tambahkan gait prior bila digunakan], <g>, w: 58mm), P((1,2), [Terapkan delay, rate limit, dan backlash], <h>, w: 58mm), P((1,3), [Simulasikan 10 substep (20 ms)], <i>, w: 58mm), P((1,4), [Hitung reward, metrik, dan observasi; tambah $t$ dengan 1], <j>, w: 58mm), D((1,5), [Jatuh, divergen,\ atau $t=1000$?], <k>, w: 33mm), A((1,6), [Akhir episode], <l>, w: 58mm),
  edge(<a>,<b>,pn), edge(<b>,<c>,pn), edge(<c>,<d>,pn), edge(<d>,<e>,pn), edge(<e>,(.5,4),(.5,0),<f>,pn),
  edge(<f>,<g>,pn), edge(<g>,<h>,pn), edge(<h>,<i>,pn), edge(<i>,<j>,pn), edge(<j>,<k>,pn), edge(<k>,<l>,pn, l[ya], label-side: left), edge(<k>,s(<k>, 35mm),s(<f>, 35mm),<f>,pn, l[tidak], label-pos: 8%))

// Perkecil diagram bila lebih lebar dari kolom teks.
#let muat(b) = { show emph: e => e.body; layout(u => { let m = measure(width: 60cm, b); let f = calc.min(1, u.width / calc.max(m.width, 1pt)); scale(f * 100%, reflow: true, b) }) }
// Kolom lapisan bergaya ResNet: kotak "fc, 128, swish" dan ukuran keluaran di kiri.
#let kolom(x, judul, par, lapis, pre, dx: -.43) = {
  (node((x,-1.15), t[*#judul*\ #par parameter], stroke: none),)
  for (i, (b, warna, uk)) in lapis.enumerate() {
    let nm = label(pre + str(i))
    if b == "+" { (node((x,i), $+$, name: nm, shape: bulat, inset: 1.6pt),) }
    else if warna == none { (node((x,i), t(b, u: 7.8pt), name: nm, stroke: none, inset: 2pt),) }
    else { (node((x,i), t(b, u: 7.8pt), name: nm, width: 30mm, height: 5.2mm, inset: 1pt, fill: warna, shape: kotak),) }
    if uk != none { (node((rel: (-19mm, 0mm), to: nm), text(7.4pt)[#uk], stroke: none, inset: 0pt),) }
    if i > 0 { (edge(label(pre + str(i - 1)), nm, pn),) }
  }
}
#let n0 = [normalisasi $mu, sigma$]
#let arsitektur = diagram(..gaya, spacing: (17mm, 3.3mm), mark-scale: 60%,
  ..kolom(0, [ARS linear], [272], (([observasi],none,34),(n0,white,none),([fc, 8, tanpa bias],abu2,8),([clip $[-1,1]$],white,none),([action servo],none,8)), "a"),
  ..kolom(1, [ARS residual], [288], (([observasi, clock],none,36),(n0,white,none),([fc, 8, tanpa bias],abu2,8),([clip $[-1,1]$],white,none),("+",white,none),([clip $[-1,1]$],white,none),([action servo],none,8)), "b"),
  edge(label("b0"),(1.46,0),(1.46,4),label("b4"),pn, corner-radius: 4pt, label: rotate(-90deg, reflow: true, text(7.4pt)[gait CPG 2 Hz]), label-pos: 50%, label-side: center),
  ..kolom(2, [Actor PPO], [56.336], (([observasi, clock],none,36),(n0,white,none),([fc, 128, swish],abu,128),([fc, 128, swish],abu,128),([fc, 128, swish],abu,128),([fc, 128, swish],abu,128),([fc, 16],abu2,16),([rata-rata 8, skala 8],white,none),([tanh],white,none),([action servo],none,8)), "c"),
  ..kolom(3, [Critic PPO], [272.897], (([observasi, clock],none,36),(n0,white,none),([fc, 256, swish],abu,256),([fc, 256, swish],abu,256),([fc, 256, swish],abu,256),([fc, 256, swish],abu,256),([fc, 256, swish],abu,256),([fc, 1],abu2,1),([value $V(bold(s))$],none,none)), "d"))

#let blok(masuk, w1, w2, ant1, ant2, luar, pintas, fungsi, pre) = diagram(..gaya, spacing: (9mm, 6mm),
  node((0,0), masuk, name: label(pre+"0"), stroke: none, inset: 2pt), node((0,1), t(w1), name: label(pre+"1"), width: 32mm, height: 6.5mm), node((0,2), t(w2), name: label(pre+"2"), width: 32mm, height: 6.5mm), node((0,3), $+$, name: label(pre+"3"), shape: bulat, inset: 2pt), node((0,4), luar, name: label(pre+"4"), stroke: none, inset: 3pt),
  node((-.62,1.5), fungsi, stroke: none),
  edge(label(pre+"0"),label(pre+"1"),pn), edge(label(pre+"1"),label(pre+"2"),pn, label-side: left, ..ant1), edge(label(pre+"2"),label(pre+"3"),pn, label-side: left, ..ant2.at(0)), edge(label(pre+"3"),label(pre+"4"),pn, label-side: left, ..ant2.at(1)),
  edge((0,.42),(1,.42),(1,3),label(pre+"3"),pn, corner-radius: 6pt, label: t(pintas), label-pos: 50%, label-side: left))
#let banding-blok = grid(columns: 2, column-gutter: 8mm, row-gutter: 3mm, align: center,
  blok($bold(x)$, [weight layer], [weight layer], (l[relu],), ((), (l[relu],)), $cal(F)(bold(x)) + bold(x)$, [$bold(x)$\ identity], $cal(F)(bold(x))$, "u"),
  blok($(bold(s)_t, t)$, [normalisasi], [bobot linear $bold(W)$], (), ((l[clip],), (l[clip],)), $bold(u)_t = bold(g)(t) + bold(r)_bold(W)(bold(s)_t)$, [$bold(g)(t)$\ gait CPG], $bold(r)_bold(W)(bold(s)_t)$, "v"),
  text(8.8pt)[(a) Residual block ResNet @he2016], text(8.8pt)[(b) Residual policy penelitian ini])

#let latih(ars, ppo) = { let w = 66mm
  grid(columns: 2, column-gutter: 5mm, align: center, row-gutter: 2.5mm, text(8.8pt)[*(a) ARS residual*], text(8.8pt)[*(b) PPO dengan gait prior*],
  diagram(..gaya, spacing: (6mm, 5.8mm),
    A((0,0), [Inisialisasi $bold(W)=bold(0)$, setara gait prior], <a1>, w: w), P((0,1), [Ambil 128 random direction $bold(delta)_k tilde cal(N)(0,1)$], <a2>, w: w), P((0,2), [Jalankan 256 episode (10 s) dengan $bold(W) plus.minus nu bold(delta)_k$], <a3>, w: w), P((0,3), [Urutkan menurut $max(R_k^+, R_k^-)$, ambil 64 direction teratas], <a4>, w: w), P((0,4), [Perbarui $bold(W)$ dengan #ars dan statistik $mu, sigma$], <a5>, w: w), D((0,5), [15 juta step?], <a6>, w: 28mm), A((0,6), [Simpan $bold(W), mu, sigma$ terakhir], <a7>, w: w),
    edge(<a1>,<a2>,pn), edge(<a2>,<a3>,pn), edge(<a3>,<a4>,pn), edge(<a4>,<a5>,pn), edge(<a5>,<a6>,pn), edge(<a6>,<a7>,pn, l[ya], label-side: left), edge(<a6>,s(<a6>, -37mm),s(<a2>, -37mm),<a2>,pn, l[tidak], label-pos: 8%)),
  diagram(..gaya, spacing: (6mm, 5.8mm),
    A((0,0), [Kumpulkan 256 episode gait CPG dengan noise action 0,1], <b1>, w: w), P((0,1), [Behaviour cloning actor terhadap perintah CPG, 4000 iterasi], <b2>, w: w), P((0,2), [Kumpulkan 327.680 transition dari 2048 environment], <b3>, w: w), P((0,3), [Hitung advantage GAE, $gamma = "0,99"$, $lambda = "0,95"$], <b4>, w: w), P((0,4), [4 epoch, 32 minibatch, maksimumkan #ppo], <b5>, w: w), D((0,5), [Jarak evaluasi\ mendatar?], <b6>, w: 28mm), A((0,6), [Pulihkan checkpoint dengan jarak evaluasi terbaik], <b7>, w: w),
    edge(<b1>,<b2>,pn), edge(<b2>,<b3>,pn), edge(<b3>,<b4>,pn), edge(<b4>,<b5>,pn), edge(<b5>,<b6>,pn), edge(<b6>,<b7>,pn, l[ya], label-side: left), edge(<b6>,s(<b6>, 37mm),s(<b3>, 37mm),<b3>,pn, l[tidak], label-pos: 8%))) }

#let prosedur(skala) = diagram(..gaya, spacing: (12mm, 7mm),
  A((0,0), [Tahan pose berdiri 10 step], <a>, w: 46mm), P((0,1), [Ukur backlash $b$ tiap jari (derajat)], <b>, w: 46mm), P((0,2), [Hitung skala $c^*$ dengan #skala], <c>, w: 46mm), P((0,3), [Mulai dari nilai terkecil antara $c^*$ dan 0,45 rad], <d>, w: 46mm),
  P((1,3), [Uji 5 s dengan pengaman], <e>, w: 42mm), D((2,3), [Hampir jatuh?], <f>, w: 25mm), P((2,2), [Turunkan skala 0,05 rad], <g>, w: 42mm), D((2,4), [Jarak masih\ naik?], <h>, w: 25mm), P((1,4), [Naikkan skala 0,05 rad], <i>, w: 42mm), A((2,5), [Tetapkan skala, ukur jarak 20 s], <j>, w: 46mm),
  edge(<a>,<b>,pn), edge(<b>,<c>,pn), edge(<c>,<d>,pn), edge(<d>,<e>,pn), edge(<e>,<f>,pn), edge(<f>,<g>,pn, l[ya], label-side: right), edge(<g>,<e>,pn, corner: left), edge(<f>,<h>,pn, l[tidak], label-side: left), edge(<h>,<i>,pn, l[ya]), edge(<i>,<e>,pn), edge(<h>,<j>,pn, l[tidak], label-side: left))
