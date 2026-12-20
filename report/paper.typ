#set page(
  paper: "a4",
  margin: (top: 19mm, bottom: 20mm, left: 16mm, right: 16mm),
  columns: 2,
  footer: context align(center)[#text(size: 8.5pt, fill: black)[#counter(page).display()]],
)

#set columns(gutter: 14pt)

#set math.equation(numbering: "(1)")

#set text(
  font: "Libertinus Serif",
  size: 9.5pt,
  fill: black,
  lang: "id",
  hyphenate: true,
)

#set par(
  justify: true,
  leading: 0.55em,
  first-line-indent: 1.2em,
)

#set heading(numbering: (..nums) => {
  let arr = nums.pos()
  if arr.len() == 1 {
    numbering("I.", arr.at(0))
  } else if arr.len() == 2 {
    numbering("A.", arr.at(1))
  } else {
    numbering("1)", arr.at(2))
  }
})

#show heading.where(level: 1): it => {
  v(10pt, weak: true)
  align(center)[
    #text(size: 10pt, weight: "bold", fill: black)[#smallcaps(it)]
  ]
  v(4pt, weak: true)
}

#show heading.where(level: 2): it => {
  v(8pt, weak: true)
  align(left)[
    #text(size: 9.5pt, weight: "bold", style: "italic", fill: black)[#it]
  ]
  v(3pt, weak: true)
}

#show figure.caption: set text(size: 8.5pt, fill: black)

#show table: set text(size: 8pt, fill: black)
#show table: set par(justify: false, leading: 0.45em)
#set table(
  stroke: (x, y) => (
    top: if y == 0 { 0.9pt + black } else if y == 1 { 0.6pt + black } else { 0pt },
    bottom: 0.6pt + black,
  ),
  inset: (x: 4pt, y: 3.5pt),
)

// ==================== HEADER ====================
#place(
  top + center,
  scope: "parent",
  float: true,
  [
    #align(center)[
      #text(size: 8.5pt, weight: "bold", tracking: 0.5pt)[
        FINAL PROJECT MATA KULIAH PEMBELAJARAN MESIN (SEMESTER 3)
      ]
      #v(4pt)
      #text(size: 15.5pt, weight: "bold")[
        Lokomosi Tangan Robot AmazingHand di Ujung Jari dengan _Reinforcement Learning_: dari Simulasi MuJoCo/MJX ke Tangan Fisik
      ]
      #v(8pt)
      #grid(
        columns: (1fr, 1fr, 1fr),
        row-gutter: 7pt,
        column-gutter: 10pt,
        align: center,
        [#text(size: 9.2pt, weight: "bold")[Benedictus Ryu Gunawan] \
         #text(size: 9pt)[NRP 5054251001]],
        [#text(size: 9.2pt, weight: "bold")[Firdaus Mangkona] \
         #text(size: 9pt)[NRP 5054251003]],
        [#text(size: 9.2pt, weight: "bold")[Hilal Tsabitul Azmi] \
         #text(size: 9pt)[NRP 5054251008]],
      )
      #v(0.4em)
      #block(width: 70%)[
        #grid(
          columns: (1fr, 1fr),
          column-gutter: 16pt,
          align: center,
          [#text(size: 9.2pt, weight: "bold")[Rasya Arya Ramadhan] \
           #text(size: 9pt)[NRP 5054251019]],
          [#text(size: 9.2pt, weight: "bold")[Muhammad Irzam Hafis Fabiansyah] \
           #text(size: 9pt)[NRP 5054251024]],
        )
      ]
      #v(2pt)
      #text(size: 9pt, style: "italic")[
        Program Studi Rekayasa Kecerdasan Artifisial, Departemen Teknik Informatika, FTEIC\
        Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia
      ]
      #v(10pt)
    ]
  ],
)

// ==================== ABSTRAK ====================
#par(first-line-indent: 0pt)[
  *Abstrak—*Penelitian ini membandingkan empat metode pengendalian lokomosi untuk tangan robot AmazingHand (empat jari, delapan servo MG90S) agar berdiri di atas ujung jarinya dan berjalan maju ke arah sumbu positif _x_. Pelatihan dijalankan secara paralel di GPU menggunakan MuJoCo/MJX dengan protokol evaluasi seragam pada 32 episode berdurasi 20 detik. Pada simulasi ideal, _baseline_ _Central Pattern Generator_ (CPG) berjalan 0,83 m tanpa jatuh, _tabular_ Q-learning hanya menyamainya (0,82 m pada tiga _seed_), _Augmented Random Search_ (ARS) dengan kebijakan linear 8×34 mencapai rata-rata 1,85 ± 0,22 m pada lima _seed_, dan _Proximal Policy Optimization_ (PPO v2) meraih 3,27 m. Meskipun demikian, tidak satu pun kebijakan hasil belajar berjalan di tangan fisik; hanya CPG yang masih melangkah sangat lambat. Pengukuran perangkat keras mengidentifikasi celah mekanis (_slack_) pada sambungan _ball joint_ sebesar 8 hingga 15 derajat atau lebih di ujung jari yang menyerap perintah kecil dari kebijakan ideal. Setelah faktor tersebut dimodelkan dalam `HandEnv v3` dan pelatihan dimulai dari _prior_ CPG, ARS _residual_ CPG kembali berjalan hingga 1,66 m (_seed_ 0) dan 1,64 m (_seed_ 1) pada kondisi uji tersulit `proxy_hard` tanpa jatuh, sekitar dua kali jarak PPO v3 (0,77 hingga 0,80 m). Seluruh hasil negatif, termasuk kegagalan awal PPO dan kegagalan transfer di meja uji, dilaporkan apa adanya sebagai dasar perbaikan mekanik dan uji perangkat keras berikutnya.
]

#v(4pt)
#par(first-line-indent: 0pt)[
  *Kata Kunci—*AmazingHand, _reinforcement learning_, ARS, PPO, Q-learning, _sim-to-real_.
]

// ==================== I. PENDAHULUAN ====================
= Pendahuluan

Pengembangan lokomosi pada tangan robot berukuran kecil menawarkan tantangan kendali yang berbeda dari robot berkaki empat konvensional. AmazingHand rancangan Pollen Robotics @pollen2025amazinghand memiliki empat jari dengan dua derajat kebebasan per jari (total delapan servo MG90S) yang dapat diarahkan menghadap ke bawah untuk menopang berat badan sekitar 0,343 kg (tangan fisik) atau 0,40 kg (model simulasi). Berbeda dari robot kuadruped yang memiliki jangkauan ayun kaki panjang, dalam rentang perintah ±0,5 rad, tiga jari AmazingHand pada posisi berdiri awal hanya terangkat 0,5 hingga 2 cm, sedangkan ibu jari mencapai sekitar 2,9 cm pada sudut _curl_ −0,5 rad (@fig_lift).

#figure(
  image("figures/fingertip_lift.png", width: 100%),
  caption: [Tinggi angkat ujung jari terhadap sudut _curl_. Area abu-abu menandai rentang perintah ±0,5 rad. Tangan ditahan di udara; tiga jari terangkat 0,5–2 cm, sedangkan ibu jari mencapai sekitar 2,9 cm pada −0,5 rad.],
  placement: bottom,
  scope: "parent",
) <fig_lift>

Laporan ini merangkum dua pertanyaan penelitian utama. Pertama, apakah kebijakan berbasis _reinforcement learning_ (RL) mampu berjalan lebih jauh daripada _gait_ buatan tangan (_Central Pattern Generator_, CPG) di dalam simulasi fisika. Kedua, apakah keunggulan tersebut bertahan saat kebijakan dipindahkan ke tangan fisik yang memiliki keterbatasan kecepatan servo, jeda komunikasi, dan kelonggaran sambungan mekanis (_slack_).

Seluruh eksperimen dilaporkan tanpa menyembunyikan hasil negatif. Kegagalan empat percobaan awal PPO, kelemahan _proxy_ simulasi dalam memprediksi kegagalan ARS ablasi C2 di tangan fisik, serta terbatasnya jumlah _seed_ pada sebagian varian disertakan agar batas interpretasi temuan tetap jelas.

// ==================== II. TINJAUAN PUSTAKA ====================
= Tinjauan Pustaka

Pendekatan klasik untuk lokomosi periodik adalah CPG, yaitu osilator _open-loop_ yang menghasilkan pola gerak ritmis tanpa bergantung pada umpan balik sensor @ijspeert2008cpg. Di bidang RL klasik, Q-learning tabular @watkins1992qlearning memetakan nilai pasangan keadaan dan aksi diskret, sehingga ruang aksi kontinu delapan servo perlu disederhanakan menjadi pemilihan parameter _gait_.

Untuk ruang aksi kontinu berdimensi rendah hingga menengah, Mania dkk. @mania2018ars memperkenalkan _Augmented Random Search_ (ARS) yang mengoptimalkan kebijakan linear statis menggunakan pencarian acak terarah pada parameter tanpa propagasi balik. Di sisi _deep reinforcement learning_, PPO @schulman2017ppo melatih jaringan saraf _actor-critic_ dengan pembaruan terklip agar perubahan kebijakan tidak terlalu drastis. Seluruh simulasi kontak dijalankan pada mesin fisika MuJoCo @todorov2012mujoco melalui implementasi paralel GPU MJX dan ekosistem Brax @freeman2021brax.

@tab_lit merangkum posisi keempat metode tersebut dalam laporan ini.

#figure(
  table(
    columns: (0.9fr, 2.2fr),
    align: (left, left),
    table.header([*Metode*], [*Pendekatan dan peran dalam laporan*]),
    [CPG @ijspeert2008cpg], [Osilator _open-loop_ periodik; _baseline_ dan _prior_ CPG],
    [Q-learning @watkins1992qlearning], [Nilai keadaan-aksi diskret; pengatur parameter CPG],
    [ARS @mania2018ars], [Kebijakan linear dengan pencarian acak terarah; kontroler utama],
    [PPO @schulman2017ppo], [Jaringan _actor-critic_ dengan pembaruan terklip; pembanding _deep RL_],
  ),
  caption: [Perbandingan metode yang dirujuk dan perannya dalam laporan ini.],
) <tab_lit>

// ==================== III. LINGKUNGAN SIMULASI & EVALUASI ====================
= Lingkungan Simulasi dan Protokol Evaluasi

#figure(
  image("figures/scene_standing_crop.png", width: 100%),
  caption: [Pose awal `home` tangan AmazingHand di simulasi MuJoCo/MJX. Telapak berada sekitar 10,4 cm di atas lantai dengan kemiringan sekitar 21 derajat.],
  placement: bottom,
) <fig_home>

== Stabilitas Numerik pada MJX

Model tangan AmazingHand diambil langsung dari aset repositori tim dengan posisi awal `home` (@fig_home) yang menempatkan telapak sekitar 10,4 cm di atas lantai (kemiringan sekitar 21 derajat). Pada eksekusi _floating point_ 32-bit di GPU (MJX), model asli mengalami divergensi (`NaN`) setelah 85 langkah karena 24 sendi pasif pada _linkage_ jari memiliki inersia sangat kecil (sekitar 10⁻⁹) tanpa redaman. Penambahan `armature="0.0001"` pada ke-24 sendi pasif di salinan model MJX mengatasi masalah tersebut. _Solver_ Newton dengan 4 iterasi menghasilkan akurasi yang setara dengan 50 iterasi dan sekitar 20% lebih cepat, dengan kecepatan simulasi sekitar 3.000 hingga 6.600 langkah kebijakan per detik pada RTX 4060 Laptop (8 GB).

== Formulasi MDP (HandEnv)

Kontrol dijalankan pada frekuensi 50 Hz (0,02 detik per langkah kebijakan, terdiri atas 10 sub-langkah fisika). Ruang aksi berupa 8 nilai pada rentang [−1, 1] yang dikonversi menjadi selisih sudut ±0,5 rad dari posisi `home`. Observasi berdimensi 34 hanya memuat sinyal yang tersedia pada perangkat keras asli: arah gravitasi lokal (3), _gyroscope_ (3), akselerometer ternormalisasi gravitasi (3), sudut relatif delapan servo (8), kecepatan sudut delapan servo (8), aksi sebelumnya (8), dan target kecepatan 0,05 m/s (1). Varian yang menggunakan sinyal pewaktu (_clock_) menambahkan komponen sinus dan kosinus sehingga berdimensi 36.

Fungsi _reward_ per langkah didefinisikan sebagai:

$ r_t &= 2,0 thin "clip"(v_t / v_"cmd", -2, 2) + 0,5 + 0,5 thin u_z \
      &quad - 0,05 sum_i (Delta a_i)^2 - 0,05 sum_i tau_i^2 - p_"palm" $ <eq_reward>

dengan $v_t$ adalah perpindahan telapak sepanjang sumbu +_x_ per langkah, $u_z$ adalah komponen tegak orientasi telapak, $Delta a_i$ adalah selisih aksi servo antar langkah, $tau_i$ adalah rasio beban torsi servo, dan $p_"palm"$ bernilai 1,0 ketika telapak menyentuh lantai. Episode dihentikan jika tinggi telapak di bawah 4 cm, kemiringan melebihi 60 derajat, simulasi mengalami divergensi, atau durasi mencapai 20 detik (1.000 langkah).

Versi pertama _reward_ memakai fungsi pelacakan kecepatan sesaat `exp(-((v - cmd)/0.05)^2)` yang memberi skor diam 1,694 per langkah, nyaris setara dengan CPG terbaik 1,722 per langkah. Di bawah _reward_ tersebut, Q-learning belajar memperpendek langkah dan berjalan mundur (−0,105 m). Pergantian ke suku progres linier pada @eq_reward menurunkan skor diam menjadi 0,956 dan menaikkan skor CPG menjadi 1,913 per langkah.

== Protokol Evaluasi Seragam

Karena fungsi _reward_ terus disesuaikan selama eksperimen, perbandingan antar metode memakai skrip evaluasi tunggal pada 32 episode berdurasi 20 detik yang sama; _return_ pelatihan tidak dipakai. Metrik yang dicatat mencakup jarak tempuh sumbu +_x_ (m), kecepatan rata-rata (m/s), persentase episode jatuh, persentase kontak telapak, dan beban torsi rata-rata terhadap batas maksimum servo.

// ==================== IV. METODOLOGI ====================
= Metodologi

== Skema Alur Pengembangan

#figure(
  align(center)[
    #box(width: 100%, stroke: 0.7pt + black, inset: 6pt)[
      #text(size: 7.8pt)[
        *1. Simulasi Ideal* (CPG, Q-Learning, ARS, PPO v1/v2)\
        $arrow.b$\
        *2. Ablasi _Sim-to-Real_* (A1–D1 pada _proxy_ fisik)\
        $arrow.b$\
        *3. Uji Tangan Fisik* (ESP32-S3 @ 50 Hz, identifikasi _slack_)\
        $arrow.b$\
        *4. HandEnv v3* (_settled reset_, _shaft sensor_, _slack_ 6–18°)\
        $arrow.b$\
        *5. Pelatihan dengan _Prior_ CPG* (PPO v3 & ARS _residual_ CPG)
      ]
    ]
  ],
  caption: [Tahapan pengembangan dan evaluasi lokomosi tangan AmazingHand dari simulasi ideal hingga `HandEnv v3`.],
) <fig_pipeline>

== Baseline CPG dan Q-Learning Tabular

_Baseline_ CPG menggunakan pola pasangan jari (_pairs_) dengan parameter yang dicari lewat _grid search_ bertahap. Pencarian awal berdurasi 5 detik sempat menyesatkan karena 6 dari 10 kandidat teratas jatuh saat diuji 20 detik penuh. Pencarian kedua (2.880 kombinasi, 20 detik) menemukan frekuensi 2,0 Hz (0,585 m), dan pencarian ketiga dengan langkah frekuensi 0,25 Hz (4.320 kombinasi) menghasilkan _gait_ terbaik pada 2,25 Hz, _stroke_ 0,15 rad, _duty_ 0,5, _side_ 0,2, dan _bias_ −0,1 rad.

Q-learning tabular tidak langsung mengendalikan delapan servo karena diskritisasi sederhana (5 level per servo) menghasilkan 5⁸ ≈ 390.000 aksi. Agen bertindak sebagai pengatur parameter CPG setiap 0,5 detik dengan 7 aksi diskret (tetap, ubah frekuensi, _stroke_, atau _bias_) pada ruang keadaan 1.701 _state_ (3 _bin_ untuk gravitasi _x_, gravitasi _y_, magnitudo _gyro_, serta level parameter CPG aktif), dengan $alpha = 0,1$, $gamma = 0,9$, dan $epsilon$ turun linear dari 0,5 ke 0,05.

== ARS Linear dan PPO

ARS mengoptimalkan matriks linear $bold(W) in RR^(8 times 34)$ (272 parameter tanpa _bias_) melalui persamaan:

$ bold(a)_t = bold(W) thin "norm"(bold(o)_t) $ <eq_ars>

dengan normalisasi observasi berbasis _running mean_ dan standar deviasi. Setiap pembaruan mengevaluasi 128 pasang perturbasi $bold(theta) plus.minus nu bold(delta)$ pada 256 lingkungan paralel berdurasi 10 detik, lalu memperbarui bobot memakai 64 arah terbaik ($nu = 0,03$, ukuran langkah 0,02) selama 6 juta langkah (sekitar 34 menit per _seed_). Varian tambahan menyertakan sinyal _clock_ 2,25 Hz (36 input) serta varian _gentle reward_ (`progress_cap=1`, `w_action_rate=0,5`, `w_torque=0,15`, 15 juta langkah).

PPO menggunakan arsitektur _actor_ MLP 4×128 (_swish_) dan _critic_ MLP 5×256 dari Brax. Empat percobaan pertama (20 juta langkah per percobaan) mengalami kegagalan konvergensi. Pada PPO v2, rentang aksi diperkecil menjadi 0,25 rad dan ditambahkan penalti postur kuadratik `w_posture=1,0` pada 2.048 lingkungan paralel dengan _learning rate_ 10⁻⁴ (jadwal KL adaptif) selama 130 juta langkah (11,9 jam).

== Model Celah Mekanis dan HandEnv v3

Pengukuran tangan fisik oleh tim mengidentifikasi lima perbedaan utama terhadap simulasi ideal: massa lebih ringan (0,343 kg dibanding 0,40 kg), jeda perintah (20–60 ms), batas kecepatan servo (5,3–11,3 rad/s atau sekitar 0,15–0,23 rad/langkah), _slack_ pada _gearbox_ dan _linkage_ (2–3° di servo, >15° di ujung jari), serta penurunan kekakuan servo (`kp` 2,0–6,0). Pada `HandEnv v3`, perbaikan tambahan diterapkan berupa _settled reset_ (menahan posisi `home` 10 langkah sebelum observasi awal agar terhindar dari lonjakan impak akselerometer), pembacaan sudut pada poros servo sebelum _slack_ (`--sensor-shaft`), perhitungan kecepatan sudut dari selisih bacaan potensiometer dengan filter EMA, serta randomisasi gesekan kontak dan torsi servo.

// ==================== V. HASIL EKSPERIMEN ====================
= Hasil Eksperimen

== Performa pada Simulasi Ideal

@tab_ideal merangkum performa keempat metode pada kondisi simulasi ideal (32 episode × 20 detik). Pada Q-learning, pengujian ulang tiga _seed_ (3.000 keputusan per lingkungan) dengan analisis _explainable AI_ (Shapley, _permutation importance_, dan pohon keputusan pengganti) menunjukkan bahwa agen hanya menyamai CPG (rata-rata 0,85 cm lebih rendah, selang kepercayaan 95%: −1,3 hingga −0,4 cm). Fitur IMU berperan sebagai penanda fase karena 93–99% variansnya terjelaskan oleh fase _gait_ 2,25 Hz. Tanpa IMU, ketiga _seed_ Q-learning memilih aksi diam (`always keep`).

#figure(
  table(
    columns: (1.6fr, 1.3fr, 0.9fr, 0.7fr, 0.6fr),
    align: (left, right, right, right, right),
    inset: (x: 3pt, y: 3.5pt),
    table.header([*Metode*], [*Jarak*], [*Kecepatan*], [*Jatuh (%)*], [*Beban*]),
    [CPG 2,25 Hz], [0,830 ± 0,010], [0,041], [0], [0,39],
    [Q-learning (3 _seed_)], [0,821], [0,041], [0], [0,40],
    [ARS _no-clock_ (_seed_ 0)], [2,087 ± 0,069], [0,104], [0], [0,87],
    [ARS _no-clock_ (5 _seed_)], [1,85 ± 0,22], [0,093], [0], [0,89],
    [ARS + _clock_ 2,25 Hz], [1,443 ± 0,108], [0,072], [0], [0,90],
    [ARS _gentle_ (15M)], [2,194 ± 0,035], [0,110], [0], [0,85],
    [PPO v2 _best_ (30,2M)], [*3,265 ± 0,012*], [*0,163*], [0], [0,62],
    [PPO v2 _final_ (130M)], [1,038 ± 0,173], [0,052], [0], [0,55],
  ),
  caption: [Perbandingan performa pada simulasi ideal (32 episode × 20 detik). Jarak dalam meter dan kecepatan dalam meter per detik. Seluruh metode diuji dengan skrip evaluasi yang sama.],
) <tab_ideal>

#figure(
  image("figures/servo_commands.png", width: 100%),
  caption: [Perintah servo jari telunjuk selama 2 detik: CPG 2,25 Hz (abu-abu) dan ARS _no-clock_ sekitar 6,3 Hz (biru) pada _seed_ 0. Osilasi cepat beramplitudo kecil ini rentan diserap `slack` sambungan saat diuji pada tangan fisik.],
  placement: top,
  scope: "parent",
) <fig_servo>

ARS _no-clock_ berjalan rata-rata 2,2 kali jarak CPG pada lima _seed_ (rentang 1,463 m pada _seed_ 1 hingga 2,087 m pada _seed_ 0) dengan ritme mandiri sekitar 6,3 Hz (@fig_servo) yang terbentuk dari umpan balik posisi sendi, kecepatan sendi, dan aksi sebelumnya. Penambahan _clock_ 2,25 Hz tidak meningkatkan performa dan justru menurunkan jarak menjadi 1,443 m. Perubahan _reward_ pada ARS _gentle_ menurunkan laju perubahan aksi sebesar 39% ($|Delta a|$ dari 0,24 menjadi 0,15), namun beban servo tetap tinggi (0,85) dan ritme bertahan di 6,3 Hz.

Pada PPO, empat percobaan awal gagal berakhir dalam kondisi berjalan: percobaan pertama (20M langkah) berakhir mundur (−0,327 m, beban 0,89), percobaan kedua hanya mencapai 0,044 m, percobaan ketiga sempat berjalan 0,427 m di 2,3M langkah sebelum runtuh ke 0,067 m, dan percobaan keempat sempat memuncak 0,814 m di 3,9M langkah sebelum jatuh dan berhenti (terpotong pada 19,7M langkah). Setelah perbaikan pada PPO v2, _checkpoint_ terbaik pada 30,2M langkah mencapai 3,265 m (3,9 kali CPG) dengan beban servo 0,62 dan ritme 4,55 Hz. Setelah 34M langkah jarak mulai menurun hingga 1,038 m pada 130M langkah (@fig_ppo), sehingga penyimpanan _checkpoint_ terbaik menjadi penentu utama.

== Ablasi Sim-to-Real dan Uji Tangan Fisik

Pada uji meja fisik (ESP32-S3, 50 Hz), tidak satu pun kebijakan hasil belajar (ARS _gentle_, ARS ablasi C2, maupun PPO v2) berhasil berjalan. Hanya CPG yang masih dapat melangkah beberapa kali dengan sangat lambat. Penyebab utamanya adalah _slack_ pada _ball joint_ _linkage_ jari yang menyerap perintah kecil dan cepat.

@tab_ablation menampilkan hasil ablasi bertahap untuk mereproduksi kegagalan tersebut di dalam simulasi pada kondisi `proxy` (0,343 kg, _slack_ 8–15°, jeda 40 ms, batas kecepatan 0,18 rad/langkah, `kp` 3,0).

#figure(
  table(
    columns: (1.3fr, 1.2fr, 0.8fr, 1.1fr, 0.6fr),
    align: (left, left, right, right, right),
    inset: (x: 3pt, y: 3.5pt),
    table.header([*Varian*], [*Tambahan*], [*Ideal (m)*], [*`proxy` (m)*], [*Jatuh (%)*]),
    [CPG], [–], [0,830], [0,028], [3],
    [ARS _gentle_], [–], [2,187], [0,000], [0],
    [A1], [Aksi ±0,9 rad], [1,841], [−0,017], [91],
    [A2], [+ _lift reward_], [0,003], [−0,072], [0],
    [B1], [+ _clock_ 2 Hz], [0,026], [−0,032], [81],
    [C1], [+ batas laju & jeda], [0,023], [0,000], [3],
    [*C2*], [*+ _slack_, DR, _noise_*], [0,084], [*0,389 ± 0,328*], [*0*],
    [D1], [PPO dgn setelan C2], [0,017], [0,030], [0],
  ),
  caption: [Ablasi _sim-to-real_ dari simulasi ideal ke kondisi `proxy` (32 episode × 20 detik). Jarak dalam meter. Kolom jatuh merujuk pada kondisi `proxy`.],
) <tab_ablation>

Kondisi `proxy` berhasil mereproduksi berhentinya ARS _gentle_ (turun dari 2,187 m ke 0,000 m) dan lambatnya CPG (0,830 m ke 0,028 m). Tanpa randomisasi (A2, B1, C1), _reward_ angkat jari dimanfaatkan lewat getaran 25 Hz satu jari di tempat tanpa perpindahan maju. C2 menutup celah tersebut dan menjadi satu-satunya kebijakan yang berjalan di `proxy` (0,389 m). Namun, karena C2 tetap gagal di tangan fisik, hasil ini membuktikan bahwa model `proxy` versi tersebut masih terlalu optimistis.

== HandEnv v3: Ronde 1 dan Ronde 2

Pada Ronde 1 `HandEnv v3` (dengan _slack_ pelatihan 8–18°), seluruh upaya pelatihan dari posisi berdiri diam gagal belajar berjalan. PPO (`v3_scratch_s0`, `_s1`, 40M langkah) bertahan pada postur kaku (~0,02 m), _warm start_ `v3_warm25` kembali berdiri diam, kurikulum `v3_cur1` jatuh 100%, dan ARS (`ars_v3_s0`, 15M langkah) tetap datar pada 0,000 m dengan _reward_ berdiri konstan 476 ± 0,3. Perubahan kecil pada parameter membuat perintah hanya beberapa derajat dan langsung terserap oleh _slack_.

Pada Ronde 2, pelatihan dimulai dari _gait_ CPG yang masih berjalan di kondisi v3 (`pairs`, 2,0 Hz, _stroke_ 0,2, _duty_ 0,75; 0,13 m di `proxy_v3`). PPO memakai _behaviour cloning_ ke jaringan kebijakan (`ppo_prior.py`), sedangkan ARS memakai skema _residual_:

$ bold(a)_t = bold(a)_t^"CPG" + bold(W) thin "norm"(bold(o)_t) $ <eq_res>

dengan inisialisasi $bold(W) = bold(0)$. Percobaan _residual_ pertama sempat terkena jebakan _reward_ (`--w-drag 0.5 --progress-cap 1`): skor awal CPG (412) berada di bawah skor berdiri diam (476), sehingga kedua _seed_ ARS belajar membatalkan langkah CPG (0,002 m). Setelah _reward_ diganti menjadi `--w-drag 0 --progress-cap 6 --w-posture 0.2` dengan rentang _slack_ 6–18° dan `--vel-from-angle`, kedua metode berhasil belajar (@tab_v3).

#figure(
  table(
    columns: (1.5fr, 0.8fr, 0.9fr, 1.05fr, 0.75fr),
    align: (left, right, right, right, right),
    inset: (x: 3pt, y: 3.5pt),
    table.header([*Kebijakan*], [*Ideal*], [*`proxy_v3`*], [*`proxy_hard`*], [*Ayun (°)*]),
    [ARS _res._ CPG (s0)], [0,287 \ (19%)], [1,095 \ (3%)], [*1,660 ± 0,066 \ (0%)*], [40],
    [ARS _res._ CPG (s1)], [0,283 \ (0%\*)], [1,261 \ (0%)], [*1,635 ± 0,062 \ (0%)*], [37],
    [PPO v3 `robust_s0`], [−0,036 \ (100%)], [1,001 \ (0%)], [0,768 ± 0,091 \ (0%)], [28],
    [PPO v3 `robust_s2`], [−0,058 \ (100%)], [1,112 \ (0%)], [0,800 ± 0,081 \ (0%)], [28],
  ),
  caption: [Hasil evaluasi Ronde 2 `HandEnv v3` dengan `evaluate_sim2real.py` (32 episode × 20 detik). Jarak dalam meter. Angka dalam kurung adalah persentase jatuh; tanda (\*) menandakan kontak telapak 73%.],
) <tab_v3>

ARS _residual_ CPG berjalan sekitar dua kali lebih jauh dari PPO v3 pada `proxy_hard` (1,635–1,660 m dibanding 0,768–0,800 m) tanpa jatuh, dengan rentang perintah 37–40° dibanding 28° pada PPO. Pada kondisi evaluasi pelatihan acaknya sendiri, ARS _seed_ 1 mencapai 1,38 ± 0,58 m (0% jatuh) dan _seed_ 0 mencapai 0,82 ± 0,62 m (16% jatuh). Di sisi lain, keempat kebijakan ini berkinerja buruk di simulasi ideal karena bergantung pada keberadaan _slack_ dan jeda yang dipakai selama pelatihan. Seluruh kebijakan v3 tetap berada pada ritme 2 Hz mengikuti _prior_ CPG.

#figure(
  image("figures/ppo_v2_curve.png", width: 100%),
  caption: [Kurva evaluasi PPO v2 selama pelatihan. Checkpoint terbaik pada 30,2 juta langkah mencapai 3,265 m, lalu jarak menurun hingga nilai akhir 1,038 m pada 130 juta langkah. Garis acuan menunjukkan CPG 0,83 m dan rata-rata ARS linear 1,85 m.],
  placement: top,
  scope: "parent",
) <fig_ppo>

// ==================== VI. KETERBATASAN DAN RENCANA ====================
= Keterbatasan dan Langkah Lanjutan

Hasil yang dilaporkan memiliki beberapa keterbatasan yang perlu diperhitungkan. Pertama, sebagian besar varian (CPG, ARS _gentle_, C2, PPO v2) hanya dijalankan dengan satu _seed_, sehingga selang kepercayaan hanya mencerminkan variasi episode evaluasi, bukan variasi pelatihan (ARS awal memakai 5 _seed_, Q-learning 3 _seed_, ARS v3 2 _seed_). Kedua, model _slack_ berbasis pita mati (_dead band_) pada target sendi belum sepenuhnya mewakili dinamika _ball joint_ asli; kelulusan C2 di `proxy` tanpa berhasil di tangan fisik menunjukkan bahwa nilai di `proxy_hard` pada Ronde 2 masih perlu diuji ulang dan belum menjamin transfer. Ketiga, log kuantitatif per model dari pengujian tangan fisik belum tersimpan di repositori, dan perbandingan kandidat `speed_robust` PPO belum dinilai dengan skrip yang sama persis dengan baris ARS.

Langkah lanjutan paling menentukan adalah menguji kebijakan v3 (ARS _residual_ CPG, PPO dengan _prior_, serta tabel _open-loop_) langsung di tangan fisik menggunakan `Firmware-AmazingHand` sambil mencatat pasangan sudut perintah terhadap sudut terukur. Data tersebut akan dipakai untuk mengkalibrasi model _slack_ di ujung _linkage_, mendampingi perbaikan mekanik guna merapatkan sambungan jari. Penambahan gangguan eksternal seperti dorongan atau lereng juga diperlukan agar umpan balik IMU memiliki fungsi koreksi yang nyata.

// ==================== VII. KESIMPULAN ====================
= Kesimpulan

Pada simulasi ideal, RL melampaui _gait_ buatan tangan: ARS linear mencapai rata-rata 1,85 ± 0,22 m (2,2 kali CPG) dan PPO v2 terbaik mencapai 3,265 m (3,9 kali CPG), sementara Q-learning tabular yang sekadar menyetel CPG tidak memberikan peningkatan berarti (0,821 m). Keunggulan ini tidak tertransfer ke tangan fisik akibat _slack_ pada sambungan _ball joint_ yang menyerap perintah kecil dan cepat, menyisakan hanya CPG yang mampu berjalan lambat. Setelah _slack_ dimasukkan ke dalam `HandEnv v3` dan pelatihan dimulai dari _prior_ CPG, ARS _residual_ kembali belajar dan berjalan hingga 1,64–1,66 m pada kondisi `proxy_hard` (sekitar dua kali PPO v3). Pengujian fisik dan perbaikan mekanik _linkage_ menjadi tahap berikutnya untuk menutup kesenjangan _sim-to-real_.

// ==================== DAFTAR PUSTAKA ====================
#bibliography("references.bib", style: "ieee", title: "Daftar Pustaka")
