<h1 align="center">Lokomosi Tangan Robot AmazingHand di Ujung Jari dengan <i>Reinforcement Learning</i>: dari Simulasi MuJoCo/MJX ke Tangan Fisik</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB" alt="Python 3.13">
  <img src="https://img.shields.io/badge/MuJoCo%20%2F%20MJX-4.0.1-1F6FEB" alt="MuJoCo / MJX 4.0.1">
  <img src="https://img.shields.io/badge/JAX-CUDA%2012-A855F7" alt="JAX CUDA 12">
  <img src="https://img.shields.io/badge/Brax-0.14.2-F28C28" alt="Brax 0.14.2">
  <img src="https://img.shields.io/badge/Hardware-ESP32--S3%20%2B%208%C3%97MG90S-E7352C" alt="ESP32-S3 + 8×MG90S">
</p>

<br>

Proyek ini melatih tangan robot [AmazingHand](https://github.com/pollen-robotics/AmazingHand) (4 jari, 8 servo MG90S) untuk **berdiri di ujung jarinya dan berjalan maju**. Pelatihan dilakukan di simulasi MuJoCo yang dijalankan paralel di GPU lewat MJX. Empat metode dibandingkan dengan kode evaluasi dan metrik yang sama: *gait* buatan tangan (CPG), Q-learning tabular, ARS, dan PPO. *Policy* yang dihasilkan kemudian diuji pada tangan fisik melalui *firmware* ESP32-S3.

Pertanyaan utamanya ada dua: (1) apakah metode yang belajar bisa berjalan lebih jauh daripada *gait* buatan tangan di simulasi, dan (2) apakah hasilnya bertahan saat dipindahkan ke tangan fisik yang murah, lambat, dan sambungannya oblak.

Final Project mata kuliah *Machine Learning* (topik *Reinforcement Learning*), Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember.

Catatan kerja lengkap, termasuk semua run yang gagal, ada di [`docs/analysis.md`](docs/analysis.md). Spesifikasi lingkungan simulasi versi terakhir ada di [`docs/HAND_ENV_V3.md`](docs/HAND_ENV_V3.md).

---

## Daftar Isi

- [Ringkasan Hasil](#ringkasan-hasil)
- [Tujuan Penelitian](#tujuan-penelitian)
- [Robot dan Simulasi](#robot-dan-simulasi)
  - [Tangan fisik](#tangan-fisik)
  - [Simulasi di GPU (MJX)](#simulasi-di-gpu-mjx)
  - [Lingkungan `HandEnv`](#lingkungan-handenv)
  - [Apa yang bisa dilakukan jari](#apa-yang-bisa-dilakukan-jari)
- [Metodologi](#metodologi)
  - [Metode yang dibandingkan](#metode-yang-dibandingkan)
  - [Evaluasi](#evaluasi)
  - [Kondisi uji *sim-to-real*](#kondisi-uji-sim-to-real)
- [Hasil Eksperimen](#hasil-eksperimen)
  - [1. Simulasi ideal](#1-simulasi-ideal)
  - [2. Ablasi *sim-to-real* dan *proxy* tangan fisik](#2-ablasi-sim-to-real-dan-proxy-tangan-fisik)
  - [3. Uji di tangan fisik](#3-uji-di-tangan-fisik)
  - [4. `HandEnv v3`: belajar di bawah sambungan oblak](#4-handenv-v3-belajar-di-bawah-sambungan-oblak)
  - [Temuan](#temuan)
- [Struktur Repositori](#struktur-repositori)
- [Artefak yang Dihasilkan](#artefak-yang-dihasilkan)
- [Reproduksibilitas](#reproduksibilitas)
  - [Lingkungan](#lingkungan)
  - [Aset model dan *firmware*](#aset-model-dan-firmware)
  - [Menjalankan](#menjalankan)
  - [Deploy ke tangan fisik](#deploy-ke-tangan-fisik)
- [Keterbatasan dan Rencana Penelitian Lanjutan](#keterbatasan-dan-rencana-penelitian-lanjutan)
- [Kesimpulan](#kesimpulan)
- [Tim Penyusun](#tim-penyusun)
- [Referensi](#referensi)

---

## Ringkasan Hasil

- **Di simulasi ideal, metode yang belajar jauh mengungguli *gait* buatan tangan.** CPG terbaik berjalan 0,83 m dalam 20 detik. ARS berjalan rata-rata 1,85 ± 0,22 m (5 *seed*), dan *checkpoint* terbaik PPO v2 berjalan **3,27 m**, 3,9 kali CPG, tanpa jatuh.
- **Q-learning tabular hanya menyamai CPG** (0,82 m, 3 *seed*). Keuntungannya datang dari memperbaiki ritme yang kurang pas, bukan dari umpan balik IMU.
- **PPO sulit dilatih.** Empat run pertama gagal: sempat menemukan *gait* lalu runtuh ke postur kaku. PPO baru berjalan setelah rentang aksi diperkecil dan ditambah penalti postur (PPO v2).
- **Tidak ada *policy* hasil belajar yang berjalan di tangan fisik.** Penyebab utamanya adalah sambungan *ball joint* yang oblak (*slack*) pada *linkage* jari: gerakan servo yang kecil habis diserap sebelum sampai ke ujung jari. Hanya CPG yang berjalan, itu pun jauh lebih lambat daripada di simulasi.
- **Dengan *slack* dimodelkan di simulasi (`HandEnv v3`), *policy* yang dimulai dari *gait* CPG bisa belajar lagi.** ARS dengan *residual* CPG berjalan sekitar **1,6 m** pada kondisi uji tersulit (`proxy_hard`, *slack* 15–18°) tanpa jatuh, sekitar 2 kali PPO v3 pada kondisi yang sama. Hasil ini baru di simulasi dan belum diuji di tangan fisik.

---

## Tujuan Penelitian

1. Membangun simulasi tangan AmazingHand yang stabil dan cepat di GPU untuk pelatihan RL.
2. Membandingkan *gait* buatan tangan (CPG), RL klasik (Q-learning tabular), pencarian acak pada *policy* linear (ARS), dan RL berbasis jaringan saraf (PPO) dengan protokol evaluasi yang sama.
3. Menjelaskan apa yang dipelajari *policy* (XAI pada Q-learning, analisis ritme dan beban servo pada ARS/PPO).
4. Mengukur celah *sim-to-real* lewat ablasi faktor-faktor tangan fisik (rentang aksi, jeda perintah, batas kecepatan servo, *slack*, massa, kekakuan servo, *noise* sensor).
5. Menguji *policy* di tangan fisik dan menggunakan hasilnya untuk memperbaiki simulasi.

Hasil negatif tetap dilaporkan, termasuk run PPO yang gagal dan kegagalan di tangan fisik.

---

## Robot dan Simulasi

### Tangan fisik

| Butir | Nilai |
|---|---|
| Mekanik | Rangka cetak 3D AmazingHand: telapak + 4 jari (telunjuk, tengah, manis, ibu jari), 2 servo per jari yang menggerakkan *linkage* dengan *ball joint* |
| Aktuator | 8 servo MG90S, dimodifikasi agar sudutnya bisa dibaca (kabel tambahan ke *wiper* potensiometer) |
| Sensor | IMU GY-521 (MPU6050) di telapak, 8 sudut servo |
| Kontroler | ESP32-S3 + driver PWM PCA9685, loop kontrol 50 Hz, terhubung ke laptop lewat USB serial |
| Massa | 343 g (model simulasi 400 g) |

Pose berdiri (`home`) menempatkan tangan di atas keempat ujung jarinya dengan telapak sekitar 10 cm di atas lantai dan miring sekitar 21°.

![Tangan berdiri di simulasi](results/slides/scene_standing.png)

### Simulasi di GPU (MJX)

Model tangan diambil dari repositori aset tim, [`RL-Assets-2026`](https://github.com/Final-Project-RKA/RL-Assets-2026). MJX menjalankan ribuan salinan simulasi secara paralel di GPU dengan presisi 32-bit.

- **Masalah:** dengan model asli, simulasi menghasilkan NaN setelah 85 langkah. Ke-24 sendi pasif pada *linkage* jari memiliki inersia sangat kecil (sekitar 1e-9) tanpa *armature*, dan *solver* 32-bit tidak stabil untuk nilai sekecil itu.
- **Solusi:** `armature="0.0001"` pada 24 sendi pasif, pada salinan model (`amazing_hand_mjx.xml`, `world_mjx.xml`). File asli tidak diubah.
- *Solver* Newton dengan 4 iterasi sama akuratnya dengan 50 iterasi dan sekitar 20% lebih cepat.
- Throughput sekitar 3.000–6.600 langkah *policy* per detik di RTX 4060 Laptop (8 GB), datar di atas 256 salinan paralel. Satu langkah *policy* = 0,02 s (50 Hz) = 10 langkah fisika.

### Lingkungan `HandEnv`

[`src/hand_env.py`](src/hand_env.py), dibungkus untuk Brax di [`src/brax_env.py`](src/brax_env.py).

**Aksi:** 8 angka dalam [−1, 1], satu per servo, sebagai *offset* dari pose `home`. Nilai 1 = `action_scale` radian (0,5 rad secara bawaan; 0,25 rad pada PPO v2; 0,55 rad pada `HandEnv v3`).

**Observasi (34 angka)**, hanya yang bisa dirasakan tangan fisik:

| Bagian | Ukuran | Keterangan |
|---|---|---|
| Arah gravitasi di kerangka IMU | 3 | Keluaran filter orientasi IMU. Sumbu "atas" dunia tidak dipakai karena membocorkan arah hadap yang tidak bisa diketahui IMU asli |
| Giroskop | 3 | |
| Akselerometer / 9,81 | 3 | |
| Sudut servo dikurangi `home` | 8 | Dibaca dari potensiometer servo yang dimodifikasi |
| Kecepatan servo × 0,1 | 8 | Di tangan fisik, dari selisih sudut antarbacaan |
| Aksi terakhir | 8 | |
| Perintah kecepatan / 0,05 m/s | 1 | Tetap 0,05 m/s |

Opsional: sin/cos dari sebuah jam (`--clock`, +2 input), sehingga *policy* linear punya rasa waktu.

***Reward* per langkah (bawaan):**

| Komponen | Bobot | Arti |
|---|---|---|
| Kemajuan | +2,0 × clip(v, ±cap·cmd) / cmd | v = perpindahan telapak ke +x per langkah; totalnya = jarak tempuh |
| Hidup | +0,5 | selama tidak jatuh |
| Tegak | +0,5 × up_z | |
| Laju aksi | −0,05 × Σ(Δaksi)² | mencegah gerakan menyentak |
| Torsi | −0,05 × Σ(beban)² | beban = gaya servo / batas gaya |
| Telapak menyentuh lantai | −1,0 | |

*Reward* versi pertama mengukur kecepatan sesaat terhadap target 0,05 m/s. Karena telapak bergerak tersendat-sendat, berdiri diam hampir sama nilainya dengan berjalan, dan Q-learning sampai belajar mundur. *Reward* diganti dengan komponen kemajuan di atas.

**Episode berakhir** jika telapak turun di bawah 4 cm, tangan miring lebih dari 60°, simulasi divergen, atau 20 detik berlalu.

**Opsi *sim-to-real*** (semua bawaannya mati, sehingga run lama tetap tereproduksi): `--delay` (jeda perintah), `--slew` (batas kecepatan servo), `--backlash` (*dead band* per sendi, model *slack*), `--mass`, `--kp` (kekakuan servo), `--jpos-noise`, `--imu-noise`, serta *reward* angkat jari (`--w-clearance`, `--w-drag`). `HandEnv v3` (cabang `strict-env`) menambah `--settle-steps`, `--friction`, `--com-shift`, `--w-pitch`, `--force`, `--sensor-shaft`, `--vel-from-angle`, `--w-posture`, dan `--cpg-prior`.

### Apa yang bisa dilakukan jari

Sebelum merancang *gait*, gerakan tiap ujung jari diukur dengan tangan ditahan di udara:

- Telunjuk, tengah, dan manis menghadap +x, ibu jari menghadap −x. Tangan ini lebih mirip tripod dengan satu kaki berlawanan daripada hewan berkaki empat.
- Setiap jari punya dua gerakan: **menekuk** (kedua servo berputar berlawanan, ujung bergerak sepanjang x) dan **ke samping** (kedua servo searah, ujung bergerak sepanjang y).
- Dalam rentang ±0,5 rad, ujung jari bergerak 3–5 cm maju-mundur tetapi hanya terangkat 0,5–2 cm, karena di pose `home` ujung jari berada dekat dasar busurnya (seperti bandul). Jadi dalam rentang itu tangan tidak bisa mengangkat dan mengayunkan kaki seperti hewan; ia harus mengandalkan urutan jari, langkah dorong yang tidak simetris, dan goyangan tangan.
- Dengan rentang lebih besar (±1,0 rad), jari bisa terangkat 4–6 cm. Telunjuk, tengah, dan ibu jari bisa diangkat sendiri-sendiri tanpa jatuh, tetapi **mengangkat jari manis sekitar 1 cm saja membuat tangan terguling.**

![Angkatan ujung jari](results/figures/fingertip_lift.png)

---

## Metodologi

### Metode yang dibandingkan

| Metode | Peran | File | Inti |
|---|---|---|---|
| CPG (*gait* buatan tangan) | Batas bawah yang harus dikalahkan | [`src/cpg.py`](src/cpg.py) | Setiap jari mengikuti langkah gergaji (dorong lalu kembali) dengan *offset* fase antarjari. Frekuensi, panjang langkah, *duty*, gerakan samping, dan *bias* dipilih dengan *grid search* (3 putaran, hingga 4.320 *gait*). Sebuah *gait* hanya dihitung jika tidak pernah jatuh dan telapak hampir tidak menyentuh lantai |
| Q-learning tabular | *Baseline* klasik | [`src/q_learning.py`](src/q_learning.py) | Tidak mengendalikan servo langsung (5⁸ ≈ 390.000 aksi terlalu banyak), melainkan **menyetel CPG** setiap 0,5 s: tetap, lebih cepat/lambat, langkah lebih panjang/pendek, condong lebih/kurang. *State*: kemiringan dan rotasi dari IMU + pengaturan *gait* (729–1.701 *state*). α 0,1, γ 0,9, ε 0,5 → 0,05, 256 salinan berbagi satu tabel |
| ARS | Metode utama | [`src/ars.py`](src/ars.py) | *Augmented Random Search* dari Brax dengan *policy* linear: 34 observasi (dinormalisasi) × matriks 8 × 34. Tiap pembaruan mencoba 128 gangguan acak pada matriks (plus dan minus) dan melangkah ke arah 64 terbaik. Tanpa CPG |
| PPO | Metode jaringan saraf | [`src/ppo.py`](src/ppo.py), [`src/ppo_v2.py`](src/ppo_v2.py) | PPO dari Brax: *actor* MLP 4 × 128 (swish), *critic* MLP 5 × 256, aksi Gaussian ter-*tanh*. 2.048 env, lr 1e-4 dengan KL adaptif, γ 0,99, entropi 0,001. PPO v2 memperkecil rentang aksi ke 0,25 rad dan menambah penalti postur |

### Evaluasi

*Reward* terus berubah selama pengembangan, jadi *reward* tidak dipakai sebagai pembanding. Setiap metode dinilai oleh kode yang sama, [`src/evaluate.py`](src/evaluate.py), pada **32 episode yang sama berdurasi 20 detik**, dengan metrik tetap:

| Skor | Arti |
|---|---|
| *distance* | meter yang ditempuh sepanjang +x sebelum episode berakhir |
| *speed* | jarak / waktu hidup |
| *fell* | persentase episode yang berakhir karena jatuh |
| *palm contact* | persentase langkah dengan telapak menyentuh lantai |
| *load* | rerata beban servo, sebagai bagian dari batas torsi |

Untuk uji *sim-to-real*, [`src/evaluate_sim2real.py`](src/evaluate_sim2real.py) juga mencatat celah ujung jari ke lantai (persentil 95, mm), rentang perintah servo (derajat), dan frekuensi dominan perintah (Hz).

### Kondisi uji *sim-to-real*

Pengukuran tangan fisik menemukan lima perbedaan dari simulator:

| | Simulator | Tangan fisik | Dimodelkan sebagai |
|---|---|---|---|
| Massa | 0,40 kg | 0,343 kg | `mass` |
| Jeda perintah | 0 | 20–60 ms | `delay`: servo menerima aksi 1–3 langkah terlambat |
| Kecepatan servo | tak terbatas | 5,3–11,3 rad/s | `slew`: target bergerak maksimal 0,15–0,23 rad per langkah |
| *Slack* (*gearbox* + *linkage*) | 0° | 2–3° di servo, lebih dari 15° di ujung jari | `backlash`: *dead band* per sendi |
| Kekakuan servo | kp 6,0 | turun saat terbebani | `kp`: 2,0–6,0 |

Kondisi uji tetap yang dipakai:

| Kondisi | Isi |
|---|---|
| *ideal* | tanpa jeda, batas kecepatan, *slack*, atau randomisasi |
| `proxy` | tangan fisik sesuai pengukuran: 0,343 kg, *slack* 8–15°, jeda 40 ms, 0,18 rad/langkah, kp 3,0 |
| `proxy_v3` | `proxy` + *reset* yang mengendap (10 langkah), gesekan lantai 0,7, sensor sudut dibaca di poros servo (sebelum *slack*) |
| `proxy_hard` | *slack* 15–18° (0,26–0,31 rad), jeda 60 ms, kp 2,5, gaya servo 70%, gesekan 0,5 |

---

## Hasil Eksperimen

### 1. Simulasi ideal

32 episode yang sama, 20 detik, satu *seed* kecuali disebutkan.

| Metode | Jarak (20 s) | Kecepatan | Jatuh | Beban | Ritme |
|---|---|---|---|---|---|
| Berdiri diam | 0,000 m | 0 | 0% | 0,04 | – |
| CPG, `pairs` 2,25 Hz, langkah 0,15 rad | 0,830 ± 0,010 m | 0,041 m/s | 0% | 0,39 | 2,25 Hz |
| Q-learning menyetel CPG (3 *seed*) | 0,82 m | 0,041 m/s | 0% | 0,40 | ~2,25 Hz |
| ARS, tanpa jam (5 *seed*) | 1,85 ± 0,22 m | 0,093 m/s | 0% | 0,89 | ~6,3 Hz |
| ARS, *reward* lembut | 2,194 ± 0,035 m | 0,110 m/s | 0% | 0,85 | ~6,3 Hz |
| PPO run 1–4 | −0,33 hingga 0,07 m | – | 0–6% | 0,89–0,93 | 3,8–4,7 Hz |
| **PPO v2, *checkpoint* terbaik (30,2 juta langkah)** | **3,265 ± 0,012 m** | **0,163 m/s** | **0%** | **0,62** | 4,55 Hz |
| PPO v2, akhir (130 juta langkah) | 1,038 ± 0,173 m | 0,052 m/s | 0% | 0,55 | 5,3 Hz |

![Jarak per metode](results/figures/distance.png)

**CPG.** Putaran pencarian pertama (5 detik per *gait*) menyesatkan: 6 dari 10 *gait* teratas ternyata jatuh pada episode penuh. Dengan penyaringan 20 detik dan grid frekuensi 0,25 Hz, *gait* terbaik naik dari 0,21 m ke 0,83 m. Puncaknya sempit: 2,0 Hz lebih lambat, 2,5 Hz mulai jatuh.

**Q-learning.** Pada CPG 2,0 Hz, Q-learning menaikkan jarak dari 0,58 m ke 0,72 m, tetapi dengan cara pindah ke ritme yang lebih baik yang terlewat oleh pencarian CPG. Setelah CPG dipusatkan ulang pada 2,25 Hz, Q-learning hanya menyamainya. Analisis XAI ([`notebook/q_learning_xai.ipynb`](notebook/q_learning_xai.ipynb)) menunjukkan:

- *gait* awal sudah berada di puncak sempit: semua tetangga yang bisa dicapai minimal 25% lebih buruk atau jatuh;
- kurva *reward* yang naik terutama karena ε yang turun, bukan karena *policy* membaik;
- frekuensi mendominasi keputusan (Shapley sekitar 59 vs sekitar 12 per fitur IMU);
- pada 2,25 Hz, fase *gait* menjelaskan 93–99% fitur IMU, jadi IMU berperan sebagai jam, bukan sensor keseimbangan. Tanpa IMU, ketiga *seed* belajar "selalu tetap";
- pada 62–83% *state* yang dikunjungi, selisih aksi terbaik dan kedua lebih kecil daripada *noise* antar-*seed*.

**ARS.** Dalam 34 menit pelatihan, ARS menemukan ritmenya sendiri (sekitar 6,3 Hz, jauh lebih cepat dari CPG) dan berjalan dengan langkah pendek dan cepat. Jam 2,25 Hz tidak membantu (1,44 m). Semua *seed* memiliki beban servo tinggi (0,87–0,90); *reward* lembut (`--progress-cap 1 --w-action-rate 0.5 --w-torque 0.15`) menghaluskan perintah 39% tetapi tidak menurunkan beban, karena beban berasal dari postur *gait*, bukan dari sentakan. Analisis tambahan ada di [`notebook/ars_analysis.ipynb`](notebook/ars_analysis.ipynb).

**PPO.** Empat run pertama (masing-masing sekitar 2 jam) gagal. Dua di antaranya sempat berjalan (0,43 m dan 0,81 m) lalu runtuh dalam ~2 juta langkah berikutnya. Semua berakhir di tempat yang sama: postur kaku dengan servo hampir *stall* (beban ~0,9) dan sedikit goyangan, yang nilainya di bawah berdiri diam. Perubahan ukuran *batch*, γ, laju belajar, dan KL adaptif tidak mencegah keruntuhan. PPO v2 menyerang postur kaku itu secara langsung, dengan rentang aksi 0,25 rad dan penalti 1,0 × kuadrat *offset* sendi dari `home`, dan untuk pertama kalinya berjalan (11,9 jam, 130 juta langkah). Setelah sekitar 34 juta langkah, jarak perlahan turun sementara *reward* masih naik: PPO berjalan di atas batas kecepatan yang dihitung *reward* (0,1 m/s), jadi ia menukar kecepatan dengan penalti yang lebih kecil. Menyimpan *checkpoint* terbaik yang menyelamatkan *policy* 3,27 m.

> Catatan: opsi `--noise` pada `ppo.py`/`ppo_v2.py` ternyata tidak berpengaruh. Distribusi `tanh_normal` bawaan Brax 0.14.2 mengeluarkan tingkat *noise* dari jaringan sendiri dan mengabaikan `init_noise_std`. Satu-satunya perbedaan nyata antara run PPO 1 dan 2 adalah bonus entropi.

### 2. Ablasi *sim-to-real* dan *proxy* tangan fisik

[`notebook/ablation_sim2real.ipynb`](notebook/ablation_sim2real.ipynb). Setiap langkah menambah satu faktor; semua run ARS memakai pengaturan *reward* lembut (15 juta langkah).

| Run | Menambahkan | Ideal | `proxy` | Jatuh (`proxy`) | Ritme (`proxy`) |
|---|---|---|---|---|---|
| CPG | | 0,830 m | 0,028 m | 3% | 2,25 Hz |
| ARS lembut | | 2,187 m | 0,000 m | 0% | 4,6 Hz |
| A1 | rentang aksi ±0,9 rad | 1,841 m | −0,017 m | 91% | 0,9 Hz |
| A2 | + *reward* angkat jari | 0,003 m | −0,072 m | 0% (telapak di lantai 98%) | 0,05 Hz |
| B1 | + jam 2 Hz | 0,026 m | −0,032 m | 81% | 2,6 Hz |
| C1 | + batas kecepatan dan jeda | 0,023 m | 0,000 m | 3% (telapak di lantai 76%) | 1,5 Hz |
| **C2** | **+ *slack*, massa, kp diacak, *noise* sensor** | 0,084 m | **0,389 ± 0,328 m** | **0%** | 6,1 Hz |
| D1 | PPO dengan pengaturan C2 | 0,017 m | 0,030 m | 0% | 2,0 Hz |

![Sapuan slack](results/ablation_sim2real/figures/backlash_sweep.png)

- **`proxy` mereproduksi kegagalan di meja uji.** ARS lembut turun dari 2,19 m ke 0,000 m. Sapuan *slack* di simulasi ideal menunjukkan ARS lembut berjalan pada 0–4° (2,2 m), melambat pada 8° (0,59 m), dan macet mulai 12°: perintahnya yang ±7–17° habis diserap *slack*.
- **C2 satu-satunya *policy* yang berjalan di `proxy`** (0,39 m, beban 0,25), dan benar-benar mengangkat jari (telunjuk 15 mm, manis 11 mm). C2 buruk di simulasi ideal karena bergantung pada jeda, batas kecepatan, dan *slack* yang dilatihkan padanya.
- ***Reward* angkat jari bisa dicurangi:** tanpa randomisasi (A2, B1, C1), *policy* menggetarkan satu jari yang terangkat pada 25 Hz dan tangan tidak bergerak.
- **PPO (D1) runtuh lagi ke berdiri diam.**

### 3. Uji di tangan fisik

Diuji di ESP32-S3 pada 50 Hz:

- **Tidak ada *policy* ARS atau PPO yang berjalan**, termasuk C2 yang lulus di `proxy`. Penyebab utama yang ditemukan tim adalah *ball joint* murah pada *linkage* jari: *slack*-nya menyerap gerakan servo sebelum sampai ke ujung jari.
- **CPG berjalan, tetapi jauh lebih lambat daripada di simulasi** (sesekali beberapa langkah). Perintah CPG lebih besar dan lebih lambat (~24° puncak ke puncak pada 2,25 Hz) daripada ARS lembut (~21° pada 6,3 Hz, kebanyakan koreksi kecil yang cepat), sehingga lebih banyak gerakan yang lolos dari *slack*.
- **Artinya `proxy` masih terlalu optimis.** Kemungkinan penyebabnya: *slack* asli lebih besar atau berperilaku berbeda dari *dead band* yang dimodelkan, dan sensor sudut di simulasi dibaca setelah *slack* sedangkan potensiometer asli membaca sebelumnya. Kedua hal ini diperbaiki di `HandEnv v3`.

### 4. `HandEnv v3`: belajar di bawah sambungan oblak

Spesifikasi: [`docs/HAND_ENV_V3.md`](docs/HAND_ENV_V3.md). Implementasi, hasil, dan bobot model ada di cabang [`strict-env`](https://github.com/Final-Project-RKA/RL-AmazingHand/tree/strict-env), belum digabung ke `main`.

`HandEnv v3` menambah *reset* yang mengendap, gesekan pada setiap kontak, pergeseran pusat massa, penalti condong ke depan, randomisasi torsi servo, sensor sudut di poros servo (sebelum *slack*), dan dua kondisi uji yang lebih keras (`proxy_v3`, `proxy_hard`). Pelatihan memakai *slack* 6–18°.

**Putaran 1: tidak ada yang belajar dari posisi berdiri.** PPO (dari nol, *warm start* dari PPO v2, kurikulum) berakhir kaku atau jatuh, dan *reward* pelatihan ARS datar di skor berdiri (476 ± 0,3) selama 15 juta langkah. Gangguan kecil ARS menghasilkan perintah beberapa derajat yang habis diserap *slack*, sehingga semua arah bernilai sama dan tidak ada sinyal belajar.

**Putaran 2: mulai dari *gait* yang sudah berjalan.** Sebuah CPG masih berjalan di bawah randomisasi v3 penuh (`pairs`, 2,0 Hz, langkah 0,2, *duty* 0,75). Untuk PPO, *gait* ini disalin ke jaringan lewat *behaviour cloning* (`ppo_prior.py`, R² 0,998) sebelum pelatihan. Untuk ARS, *policy* dibuat *residual*: `aksi = CPG + W × observasi` (`--cpg-prior`), sehingga titik awal ARS (W = 0) persis *gait* tersebut. *Reward* juga diperbaiki: penalti seret jari (`w_drag`) 0,5 dengan batas kemajuan 1× ternyata membuat berdiri diam lebih bernilai daripada berjalan, sehingga diganti menjadi `w_drag` 0, batas kemajuan 6×, dan penalti postur 0,2.

Jarak (20 s, 32 episode) dan persentase jatuh pada keempat kondisi:

| *Policy* | Ideal | `proxy` | `proxy_v3` | `proxy_hard` |
|---|---|---|---|---|
| ARS *residual* CPG, *seed* 0 | 0,29 m (19%) | 0,52 m (16%) | 1,10 m (3%) | **1,66 ± 0,07 m (0%)** |
| ARS *residual* CPG, *seed* 1 | 0,28 m (0%) | 0,70 m (0%) | 1,26 m (0%) | **1,64 ± 0,06 m (0%)** |
| PPO v3 dengan *prior* CPG, *seed* 0 | −0,04 m (100%) | 0,21 m | 1,00 m | 0,77 m |
| PPO v3 dengan *prior* CPG, *seed* 2 | −0,06 m (100%) | 0,17 m | 1,11 m | 0,80 m |
| PPO v3 `speed_robust` (dinilai terpisah oleh Ryu) | – | – | 1,61 m | 1,06 m |

- **Memulai dari *gait* yang berjalan memecahkan kebuntuan.** Kedua metode belajar di bawah *slack* yang sebelumnya mematikan sinyal belajar.
- **ARS paling tahan terhadap *slack* terbesar:** sekitar 1,65 m di `proxy_hard` tanpa jatuh pada kedua *seed*. Rentang perintah ARS sekitar 40–50° puncak ke puncak, dibanding sekitar 30° pada PPO, sehingga lebih banyak gerakan yang lolos dari *slack*.
- **Seperti C2, *policy* v3 buruk di simulasi ideal**: mereka bergantung pada *slack* dan jeda yang dilatihkan, dan gerakan besarnya membuat tangan jatuh saat sambungannya rapat.
- **Hasil uji tangan fisik untuk *policy* v3 belum tercatat di repositori ini.**

### Temuan

- **Di simulasi, RL jelas lebih baik dari *gait* buatan tangan.** ARS sekitar 2,2 kali dan PPO v2 3,9 kali jarak CPG, tanpa jatuh.
- **RL klasik terbatas oleh ruang aksinya.** Q-learning yang hanya menyetel CPG tidak bisa melampaui puncak sempit tempat ia dimulai.
- **ARS sederhana tetapi andal; PPO kuat tetapi rapuh.** ARS dengan *policy* linear berhasil dengan pengaturan bawaan dalam 34 menit. PPO butuh lima percobaan dan perubahan rentang aksi serta penalti postur, tetapi akhirnya memberi *policy* terbaik di simulasi ideal dengan beban servo lebih rendah.
- **Celah *sim-to-real* didominasi *slack* mekanik.** Perintah kecil dan cepat yang optimal di simulasi ideal habis diserap *ball joint*. Besar gerakan harus disesuaikan dengan besar *slack*: terlalu kecil tangan diam, terlalu besar tangan jatuh saat sambungan rapat.
- **Lulus di *proxy* bukan bukti cukup untuk *deploy*.** C2 berjalan di `proxy` tetapi tidak di tangan fisik.
- **Di bawah *slack* besar, mulailah dari *gait* yang sudah berjalan.** Dari posisi berdiri tidak ada sinyal belajar; dengan *prior* CPG, ARS dan PPO kembali bisa belajar.
- ***Reward* harus diperiksa terhadap berdiri diam.** Dua kali (*reward* kecepatan versi pertama dan *reward* v3 putaran 1) *reward* membuat berdiri diam lebih bernilai daripada berjalan.

---

## Struktur Repositori

```
.
├── src/
│   ├── scene.py               path model dari RL-Assets-2026
│   ├── hand_env.py            HandEnv: observasi, aksi, reward, opsi sim-to-real
│   ├── brax_env.py            pembungkus Brax + flag CLI HandEnv bersama
│   ├── evaluate.py            skor per episode (jarak, kecepatan, jatuh, telapak, beban)
│   ├── evaluate_sim2real.py   skor pada kondisi ideal / proxy (+ celah jari, rentang, ritme)
│   ├── cpg.py                 gait buatan tangan dan grid search
│   ├── q_learning.py          Q-learning tabular yang menyetel CPG
│   ├── q_analysis.py          analisis XAI Q-learning
│   ├── ars.py                 pelatihan ARS (Brax)
│   ├── ppo.py, ppo_v2.py      pelatihan PPO (Brax); v2 = rentang aksi kecil + penalti postur
│   ├── view_cpg.py, view_ars.py, view_ppo.py   video MP4 dari policy tersimpan
│   ├── finger_lift_video.py   video uji angkat jari
│   ├── figures.py             gambar di results/figures/
│   ├── fall.py, check_model.py, test_loader.py, hold_test.py, test_env.py   uji kewarasan model dan env
├── notebook/
│   ├── q_learning_xai.ipynb       Q-learning + XAI (3 seed)
│   ├── ablation_sim2real.ipynb    ablasi sim-to-real A1–D1
│   └── ars_analysis.ipynb         analisis komparatif ARS
├── results/                   hasil semua run: .json (pengaturan + skor), bobot (.npz / .pkl), video (.mp4)
│   ├── figures/               gambar ringkasan
│   ├── slides/                klip dan gambar untuk presentasi
│   ├── q_learning_xai/        keluaran notebook Q-learning
│   └── ablation_sim2real/     keluaran notebook ablasi
├── docs/
│   ├── analysis.md            catatan kerja lengkap, semua run termasuk yang gagal
│   └── HAND_ENV_V3.md         spesifikasi HandEnv v3
├── RL-Assets-2026/            submodule: model MuJoCo tangan dan scene
├── Firmware-AmazingHand/      submodule: firmware ESP32-S3 + bridge deploy Python
├── contoh/contoh.ipynb        template notebook dari mata kuliah
├── backup/                    salinan cadangan
└── pyproject.toml, uv.lock    lingkungan Python
```

Ketiga notebook memakai susunan yang sama: sel judul, Import, Konfigurasi, bagian bernomor dengan sel **Interpretasi** setelah setiap hasil, dan bagian Kesimpulan. Notebook disimpan lengkap dengan output.

---

## Artefak yang Dihasilkan

| Path | Isi |
|---|---|
| `results/<run>.json` | pengaturan run, kurva evaluasi selama pelatihan, dan skor akhir pada 32 episode |
| `results/<run>_params.npz` | bobot ARS (dibaca `evaluate_sim2real.py`, `view_ars.py`) |
| `results/<run>_params.pkl`, `_best_params.pkl` | bobot PPO akhir dan *checkpoint* terbaik |
| `results/<run>.mp4` | video *policy* (`cpg`, `ars_noclock`, `ars_gentle`, `ppo_v2_best`, ...) |
| `results/sim2real.json`, `sim2real_check.json` | skor ideal vs `proxy` |
| `results/q_table.npy`, `q_learning.json` | tabel Q dan skornya |
| `results/abl_*` | run ablasi A1–D1 |

Cabang `strict-env` menambah `results/ppo_v3/` (run PPO v3, pencarian CPG v3, *prior*), `results/ars_v3_*` (run ARS v3 beserta skrip peluncurnya), dan `results/ars_v3_sim2real.json` (tabel empat kondisi di atas).

---

## Reproduksibilitas

### Lingkungan

Python 3.13 dan GPU NVIDIA dengan CUDA 12. Dengan [uv](https://docs.astral.sh/uv/):

```bash
git clone --recurse-submodules https://github.com/Final-Project-RKA/RL-AmazingHand.git
cd RL-AmazingHand
uv sync
```

Sebagian besar run dilakukan di RTX 4060 Laptop (8 GB). Penjelasan Q-learning (XAI) dan ablasi *sim-to-real* dijalankan di RTX PRO 6000. Throughput MJX datar di atas 256 env, jadi jumlah env terutama memengaruhi ukuran *batch*, bukan kecepatan.

### Aset model dan *firmware*

- **`RL-Assets-2026`** berisi `world.xml` dan salinan MJX-nya (`world_mjx.xml`, `amazing_hand_mjx.xml`); path-nya diatur di [`src/scene.py`](src/scene.py). File *mesh* ada di `RL-Assets-2026/assets/`, folder yang diabaikan oleh repositori aset, sehingga *clone* bisa saja tidak menyertakannya. Pastikan folder itu terisi.
- **`Firmware-AmazingHand`** berisi *firmware* ESP32-S3 (PlatformIO) dan jembatan Python 50 Hz untuk tangan fisik. Jika *clone* tanpa `--recurse-submodules`, jalankan `git submodule update --init`.

### Menjalankan

Uji kewarasan:

```bash
uv run python src/fall.py          # jatuhkan tangan ke lantai di viewer MuJoCo
uv run python src/check_model.py   # simulasi 2 detik tanpa tampilan
uv run python src/test_loader.py   # model termuat dan keyframe home berdiri
uv run python src/hold_test.py     # motor menahan tangan di pose home
uv run python src/test_env.py      # HandEnv: aksi nol tidak jatuh, aksi acak kecil
```

Pelatihan (setiap trainer punya `--quick` untuk *smoke test* tanpa menyimpan apa pun):

```bash
uv run python src/q_learning.py --decisions 3000
uv run python src/ars.py --steps 6e6 --name ars_noclock
uv run python src/ars.py --steps 15e6 --progress-cap 1 --w-action-rate 0.5 --w-torque 0.15 --name ars_gentle
uv run python src/ppo_v2.py --steps 40e6 --name ppo_v2      # 30–40 juta langkah sudah cukup
```

`ars.py` dan `ppo*.py` menerima flag `HandEnv` dari [`src/brax_env.py`](src/brax_env.py) (`--action-scale`, `--clock`, `--delay`, `--slew`, `--backlash`, `--mass`, `--kp`, `--jpos-noise`, `--imu-noise`, `--w-clearance`, `--w-drag`, ...). Pengaturan lengkap setiap run tersimpan di bagian `settings` pada file `results/<run>.json`-nya.

Evaluasi dan video:

```bash
uv run python src/evaluate_sim2real.py cpg ars_gentle abl_C2 ppo_v2_best   # menulis results/sim2real.json
uv run python src/view_ars.py ars_gentle
uv run python src/view_ppo.py ppo_v2 --best
uv run python src/figures.py
```

Run panjang (PPO v2 butuh hampir 12 jam) sebaiknya dijalankan sebagai layanan terpisah agar tidak terputus saat laptop *sleep*, misalnya `systemd-run --user --unit=ppo systemd-inhibit --what=sleep:idle uv run python src/ppo_v2.py ...`.

Untuk `HandEnv v3`, *checkout* cabang `strict-env`; skrip peluncur run ARS v3 ada di `results/ars_v3_*.sh`.

### Deploy ke tangan fisik

Lihat README di [`Firmware-AmazingHand`](https://github.com/Final-Project-RKA/Firmware-AmazingHand): daftar komponen, *wiring*, kalibrasi sudut servo (disimpan di NVS), menu serial ASCII, dan `scripts/deploy_rl.py` yang menjalankan CPG, Q-learning, ARS, PPO, atau tabel *open-loop* pada 50 Hz lewat protokol serial biner (watchdog 100 ms, *cutoff* hardware, *soft-start*).

---

## Keterbatasan dan Rencana Penelitian Lanjutan

### Keterbatasan

- **Sedikit *seed*.** CPG dan sebagian besar run ARS/PPO hanya satu *seed* (ARS awal 5 *seed*, Q-learning 3, ARS v3 2). Selang kepercayaan pada tabel mencakup variasi episode, bukan variasi pelatihan.
- ***Proxy* tangan fisik terlalu optimis.** Model *slack* berupa *dead band* pada target sendi belum menangkap perilaku *ball joint* asli; C2 lulus di `proxy` tetapi gagal di tangan fisik.
- **Belum ada data kuantitatif dari tangan fisik.** Hasil di meja uji dilaporkan secara kualitatif oleh tim; log per model belum ada di repositori.
- **Perbandingan v3 belum sepenuhnya setara.** `speed_robust` PPO dinilai dengan skrip Ryu, bukan skrip yang menilai baris ARS, dan tidak punya skor `proxy`.
- **Beban servo.** ARS di simulasi ideal memakai 85–90% batas torsi, dan ritme 6 Hz mungkin di luar kemampuan MG90S.
- **Tujuan masih sempit.** Kecepatan target dan arah tetap (0,05 m/s ke +x), lantai datar, tanpa dorongan.

### Rencana lanjutan

- **Uji *policy* v3 (ARS *residual* CPG, PPO dengan *prior*) di tangan fisik** dengan pencatatan sudut perintah vs sudut terukur, untuk mengkalibrasi model *slack*.
- **Perbaikan mekanik** (*linkage* yang lebih rapat): ARS lembut masih berjalan di simulasi hingga *slack* 4–8°, jadi perbaikan ini membantu semua metode.
- **Model *slack* yang lebih realistis**, misalnya *slack* pada *linkage* di ujung jari, bukan hanya pada target sendi.
- **Penalti untuk berjalan di atas kecepatan perintah**, bukan hanya memotong *reward*, serta perbaikan *reward* angkat jari (kemajuan ujung jari per siklus).
- **Lebih banyak *seed*** untuk C2 dan run v3, serta penilaian semua *policy* v3 dengan satu skrip yang sama.
- **Gangguan** (dorongan, lereng, variasi gesekan) agar umpan balik sensor punya sesuatu untuk dikoreksi.

---

## Kesimpulan

Di simulasi, *reinforcement learning* mengajari tangan AmazingHand berjalan jauh lebih cepat daripada *gait* buatan tangan: ARS dengan *policy* linear sekitar 2,2 kali dan PPO v2 3,9 kali jarak CPG, sedangkan Q-learning tabular yang hanya menyetel CPG sekadar menyamainya. Keunggulan itu tidak bertahan di tangan fisik, karena *slack* pada *ball joint* menyerap gerakan kecil dan cepat yang dipelajari di simulasi ideal; hanya CPG, dengan gerakan yang lebih besar dan lambat, yang masih berjalan. Setelah *slack* dimodelkan dan pelatihan dimulai dari *gait* CPG yang sudah berjalan, ARS kembali belajar dan berjalan sekitar 1,6 m pada kondisi uji tersulit. Langkah berikutnya yang paling menentukan adalah menguji *policy* ini di tangan fisik dan merapatkan sambungan mekaniknya.

---

## Tim Penyusun

| Nama |
|---|
| Rasya Arya Ramadhan |
| Benedictus Ryu Gunawan |
| Hilal Tsabituls Azmi |
| Firdaus Mangkona |
| Muhammad Irzam Hafis Fabiansyah |

---

## Referensi

- Pollen Robotics, *AmazingHand*: desain tangan robot sumber terbuka. https://github.com/pollen-robotics/AmazingHand
- Todorov, E., Erez, T., & Tassa, Y. (2012). MuJoCo: A physics engine for model-based control. *IEEE/RSJ IROS*.
- Freeman, C. D., Frey, E., Raichuk, A., Girgin, S., Mordatch, I., & Bachem, O. (2021). Brax: A differentiable physics engine for large scale rigid body simulation. *NeurIPS Datasets and Benchmarks*.
- Mania, H., Guy, A., & Recht, B. (2018). Simple random search of static linear policies is competitive for reinforcement learning. *NeurIPS*.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.
- Ijspeert, A. J. (2008). Central pattern generators for locomotion control in animals and robots: A review. *Neural Networks*, 21(4), 642–653.
