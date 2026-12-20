#import "templat.typ": tabel
#let gb(nama, w: 100%, ket) = figure(image("figures/" + nama + ".pdf", width: w), caption: ket)

= Hasil <sec-hasil>
== Kinerja pada simulasi ideal
@fig-jarak dan @tab-ideal merangkum tahap pertama. CPG hasil tuning menempuh 0,83 m. ARS linear rata-rata menempuh 1,85 ± 0,22 m pada lima seed, dan setiap seed mengungguli CPG. ARS gentle mencapai 2,19 m. Checkpoint terbaik PPO v2 mencapai 3,27 m, atau 3,9 kali jarak CPG, dengan beban servo yang lebih rendah daripada ARS. PPO tahap 1 praktis diam. Angka pada tabel ini adalah kinerja tiap policy akhir, bukan ukuran keunggulan algoritme, karena konfigurasi pelatihannya berbeda. Perbandingan pada jumlah step yang setara disajikan setelahnya.

#gb("jarak")[Jarak tempuh setiap metode pada simulasi ideal. Error bar menunjukkan standar deviasi antar-seed untuk ARS linear, serta antarepisode untuk metode lain. Lingkaran menunjukkan nilai tiap seed. PPO tahap 1 diwakili oleh yang terbaik dari tiga percobaan yang berkas hasilnya tersimpan.] <fig-jarak>

#figure(tabel((1fr, auto, auto, auto, auto, auto), ([Metode], [Jarak (m)], [Kecepatan (cm/s)], [Beban servo], [Frekuensi (Hz)], [Parameter]), rata: center,
  [CPG hasil tuning], [0,83 ± 0,01], [4,1], [0,39], [2,25], [7],
  [ARS linear], [1,85 ± 0,22\*], [9,3], [0,87 sampai 0,90], [6,3], [272],
  [ARS gentle], [2,19 ± 0,04], [10,9], [0,85], [6,35], [272],
  [PPO v2, checkpoint terbaik], [3,27 ± 0,01], [16,3], [0,62], [4,55], [56.080],
  [PPO v2, checkpoint akhir], [1,04 ± 0,17], [5,2], [tidak dicatat], [tidak dicatat], [56.080],
  catatan: [\* Standar deviasi antar-seed. Parameter CPG adalah pola, frekuensi, amplitudo, bagian dorong, amplitudo samping, fase samping, dan bias.]),
  caption: [Hasil pada kondisi ideal, 32 episode berdurasi 20 s.]) <tab-ideal>

=== Perbandingan pada jumlah step yang setara
PPO v2 dilatih 130 juta step, sedangkan ARS linear hanya 6 juta. Action scale dan reward keduanya juga berbeda. @tab-setara karena itu membandingkan kecepatan evaluasi pada jumlah step yang berdekatan. Pada sekitar 6 juta step, kedua ARS lebih cepat daripada PPO v2, yaitu 11,2 dan 10,6 cm/s berbanding 9,4 cm/s. PPO v2 masih jatuh pada 94% episode di evaluasi sebelumnya (5,2 juta step). Pada sekitar 15 juta step urutannya berbalik. PPO v2 mencapai 16,0 cm/s, sedangkan ARS gentle mendatar pada 11,6 cm/s.

#figure(tabel((1fr, auto, auto, auto, auto, auto, auto), ([Metode], [$c$ (rad)], [$w_p$], [$kappa$], [Sekitar 6 juta step], [Sekitar 15 juta step], [Terbaik (step)]), rata: center,
  [ARS linear, 5 seed], [0,50], [0], [2], [11,2 ± 0,4], [tidak dilatih], [11,2 (6 juta)],
  [ARS gentle, 1 seed], [0,50], [0], [1], [10,6], [11,6], [11,8 (12,1 juta)],
  [PPO tahap 1, 3 percobaan], [0,50], [0], [2], [−1,1 sampai 0,1], [−1,2 sampai 0,3], [2,1 (2,3 juta)],
  [PPO v2, 1 seed], [0,25], [1,0], [2], [9,4], [16,0], [16,3 (30,2 juta)],
  catatan: [Kecepatan evaluasi dalam cm/s dari kurva pelatihan. Episode evaluasi ARS berdurasi 10 s dan PPO 20 s. Titik evaluasi yang dipakai adalah 6,0 sampai 6,1 juta (ARS), 6,9 juta (PPO tahap 1), dan 6,6 juta (PPO v2), lalu 15,1; 13,8; dan 15,7 juta. Percobaan PPO tahap 1 yang keempat sempat mencapai 4,1 cm/s pada 3,9 juta step lalu runtuh, dan hanya tercatat di dokumen kerja. ± adalah standar deviasi antar-seed.]),
  caption: [Kecepatan pada jumlah step yang setara beserta perbedaan konfigurasinya.]) <tab-setara>

Dua kesimpulan dapat diambil. Pada konfigurasi yang sama dengan ARS linear ($c = "0,50"$ rad tanpa posture penalty), keempat percobaan PPO tidak mempertahankan gait sampai akhir. Pada konfigurasi yang diubah, PPO melampaui ARS setelah step yang cukup. ARS tidak pernah dilatih dengan konfigurasi PPO v2, dan PPO v2 hanya memiliki satu seed. Selisih 3,27 m terhadap 2,19 m karena itu tidak dapat dibaca sebagai keunggulan algoritme.

=== Dinamika pelatihan
ARS melampaui CPG setelah 1 sampai 2 juta step dan masih naik ketika pelatihan berakhir (@fig-kurva-ideal\a). Percobaan PPO tahap 1 sempat mencapai puncak lalu kembali ke perilaku berdiri. Percobaan ketiga mencapai 0,43 m pada 2,3 juta step, dan percobaan keempat 0,81 m pada 3,9 juta step, tetapi keduanya runtuh setelahnya.

#gb("latih")[Kurva pelatihan. (a) Kecepatan evaluasi ARS, PPO tahap 1, dan awal PPO v2. Kecepatan dipakai karena durasi episode evaluasi keduanya berbeda. (b) Jarak dan reward PPO v2. Puncak jarak terjadi sebelum puncak reward. Kurva percobaan PPO keempat tidak tersimpan sehingga tidak digambar.] <fig-kurva-ideal>

PPO v2 memperbaiki hal tersebut dengan action scale yang lebih kecil, posture penalty, dan learning rate yang lebih rendah. Jaraknya mencapai puncak pada 30,2 juta step, lalu turun perlahan menjadi 1,04 m pada akhir pelatihan (@fig-kurva-ideal\b). Reward baru mencapai puncaknya pada 53,7 juta step, ketika jarak sudah turun menjadi 2,85 m. Keduanya berpisah karena suku kemajuan dibatasi pada $kappa v^* = "0,1"$ m/s, sedangkan policy terbaik sudah bergerak 0,16 m/s. Di atas batas itu, berjalan lebih cepat tidak lagi dihargai. Pemilihan model berdasarkan reward akan menghasilkan policy yang lebih buruk daripada pemilihan berdasarkan jarak evaluasi.

=== Bentuk perintah servo
Ketiga metode menggerakkan jari dengan cara berbeda (@fig-perintah). CPG memakai gerak besar dan lambat dengan rentang 24,3° pada 2,25 Hz. ARS memakai gerak cepat pada sekitar 6,35 Hz dengan rentang 21,6°. PPO v2 memakai rentang terkecil, yaitu 18,3°, pada 4,55 Hz. Policy yang paling jauh di simulasi ideal justru memakai gerak paling kecil. Pengamatan ini menjadi penting ketika backlash diperhitungkan.

#gb("perintah")[Perintah dua servo dengan rentang terbesar selama 2 s (kiri) dan rata-rata spektrum delapan servo (kanan) pada satu episode kondisi ideal. Puncak spektrum satu episode dapat sedikit berbeda dari rata-rata 32 episode pada @tab-ideal.] <fig-perintah>

=== Apakah feedback IMU membantu gait
Bagian ini memakai Q-learning sebagai alat periksa, bukan sebagai metode pembanding. Q-learning dengan IMU menempuh 0,830, 0,839, dan 0,795 m pada tiga seed, sedangkan CPG tetap menempuh 0,830 m. Selisih rata-ratanya −0,85 cm (CI 95% −1,30 sampai −0,39 cm, $p = "0,0006"$). Versi tanpa IMU menempuh 0,830 m pada semua seed (@fig-qlearn). Pada lantai datar tanpa gangguan, input IMU tidak menambah jarak.

Analisis Shapley menunjukkan penyebabnya. Frekuensi gait saat ini memberi atribusi 59,4, sedangkan setiap input IMU hanya sekitar 11 sampai 12. Fase gait menjelaskan 93 sampai 99% variasi fitur IMU, sehingga pembacaan IMU terutama mengulang informasi osilator. IMU pada tugas ini berperan seperti clock, bukan sensor keseimbangan. Temuan ini muncul lagi pada PPO (@sec-isi). Pada 62 sampai 83% keputusan, selisih nilai antara dua action terbaik lebih kecil daripada perbedaan antar-seed, dan ketiga seed memilih action yang sama hanya pada 49,8% keputusan.

#gb("qlearn")[Analisis Q-learning. (a) Jarak rata-rata per keputusan selama pelatihan, dihaluskan dengan jendela 60 keputusan. (b) Jarak akhir tiap seed. (c) Atribusi Shapley terhadap selisih nilai antara mempercepat dan memperlambat gait.] <fig-qlearn>

== Kegagalan pada tangan nyata
Policy ARS dan PPO tidak menghasilkan gerak berjalan pada tangan nyata, termasuk varian ablation C2 yang diuji kemudian. CPG semula dilaporkan tidak bergerak, lalu pada pengujian berikutnya berjalan lambat, beberapa langkah sesekali, dan jauh dari 0,83 m di simulasi. Pengujian ini hanya tercatat secara kualitatif. Jarak, jumlah percobaan, dan log tiap policy tidak tersedia, sehingga tidak ada angka yang dapat dilaporkan. Pemeriksaan mekanis menunjuk backlash pada sambungan bola jari sebagai penyebab utama, tetapi dugaan ini belum diuji dengan mengganti sambungannya.

== Ablation study pada kondisi proxy
Kondisi proxy mereproduksi kegagalan tersebut. ARS gentle turun dari 2,19 m menjadi 0,00 m, dan CPG turun dari 0,83 m menjadi 0,03 m (@tab-ablasi dan @fig-ablasi\a).

#figure(tabel((auto, 1fr, auto, auto, auto, auto), ([Varian], [Faktor yang ditambahkan], [Ideal (m)], [Proxy (m)], [Jatuh, proxy], [Frekuensi, proxy (Hz)]), rata: center,
  [CPG], [baseline], [0,830 ± 0,010], [0,028 ± 0,174], [3%], [2,25],
  [ARS gentle], [baseline], [2,187 ± 0,035], [0,000 ± 0,001], [0%], [4,58],
  [A1], [action ±0,9 rad], [1,841 ± 0,072], [−0,017 ± 0,036], [91%], [0,87],
  [A2], [finger-lift reward], [0,003 ± 0,002], [−0,072 ± 0,010], [0%\*], [0,05],
  [B1], [clock 2 Hz], [0,026 ± 0,000], [−0,032 ± 0,043], [81%], [2,63],
  [C1], [delay dan rate limit], [0,023 ± 0,001], [0,000 ± 0,080], [3%\*], [1,51],
  [C2], [backlash, massa, $k_p$, noise], [0,084 ± 0,002], [*0,389 ± 0,328*], [0%], [6,05],
  [D1], [PPO pada konfigurasi C2], [0,017 ± 0,050], [0,030 ± 0,002], [0%], [2,00],
  catatan: [\* Telapak menyentuh lantai pada 98% (A2) dan 76% (C1) step, sehingga tangan tidak lagi berdiri di atas jari.]),
  caption: [Hasil ablation study. Varian bersifat kumulatif dan masing-masing dilatih dengan satu seed. D1 mengganti ARS pada C2 dengan PPO.]) <tab-ablasi>

C2 adalah satu-satunya konfigurasi yang berjalan pada proxy. Selisihnya terhadap ARS gentle 0,389 m (CI 95% 0,272 sampai 0,500 m, $p < 10^(-9)$). C2 mengangkat telunjuk 15 mm dan jari manis 11 mm, sedangkan ARS gentle tidak melewati 3 mm. Memperbesar action range saja (A1) tidak membantu dan membuat 91% episode jatuh.

Hasil ini tidak menunjukkan faktor mana yang membuat C2 berhasil. C2 menambahkan backlash, massa, $k_p$, dan noise sekaligus, dan reward-nya berbeda dari ARS gentle serta A1. Setiap varian juga hanya dilatih dengan satu seed. Kesimpulan yang dapat ditarik terbatas pada konfigurasi C2 secara utuh. Pemisahan pengaruh tiap faktor memerlukan pelatihan ulang dengan satu faktor yang diubah dan beberapa seed.

Sweep backlash memisahkan pengaruh backlash dari faktor lain (@fig-ablasi\b). ARS gentle bertahan sampai 4°, turun menjadi 0,59 m pada 8°, dan berhenti pada 12°. PPO v2 turun dari 3,27 m menjadi 2,54 m pada 4° dan 1,15 m pada 8°, lalu juga berhenti pada 12°. Analisis gerak poros menunjukkan mekanismenya. Pada proxy hanya 34,5% gerak poros servo ARS gentle yang sampai ke sendi. Pada PPO v2 angkanya 39,7%, sedangkan pada C2 mencapai 89,8%.

#gb("ablasi")[(a) Jarak delapan konfigurasi pada kondisi ideal dan proxy. (b) Jarak ketika hanya backlash yang dinaikkan pada simulasi ideal.] <fig-ablasi>

Varian A2, B1, dan C1 memperlihatkan reward hacking. Policy mengangkat satu jari lalu menggetarkannya pada 25 Hz, yaitu frekuensi tertinggi yang dapat diwakili pada kendali 50 Hz. Separuh getaran dihitung sebagai ayunan maju, sehingga finger-lift reward diperoleh tanpa perpindahan. Eksploitasi ini hilang setelah randomisasi penuh pada C2, kemungkinan karena getaran kecil tidak lagi sampai ke sendi ketika backlash dimodelkan.

== Pembelajaran pada HandEnv v3
=== Dari pose berdiri
Dengan backlash 8 sampai 18° selama pelatihan, pembelajaran dari pose berdiri gagal pada kedua metode (@fig-kurva). Reward ARS bertahan pada 476 selama 15 juta step, yaitu nilai untuk berdiri diam. PPO dengan anggaran 40 juta step hanya mencapai 0,03 m dan menahan pose kaku. Meneruskan PPO v2 tanpa gait prior juga gagal. Pada skala 0,25 rad gait yang diwarisi memudar, dan pada skala 0,55 rad semua episode jatuh.

=== Reward trap pada gait prior
Penambahan gait prior belum cukup. ARS residual pertama mempertahankan reward ronde 1 dan belajar membatalkan gait prior, sehingga jarak akhirnya hanya 0,002 m. Penyebabnya terlihat pada reward awal (@fig-kurva\c). Gait prior memperoleh 412 per episode, sedangkan diam berdiri memperoleh 476. Drag penalty menelan sekitar 510, sementara suku kemajuan yang dibatasi pada $kappa = 1$ hanya memberi sekitar 76. Untuk reward tersebut, berdiri diam memang lebih menguntungkan daripada berjalan.

Penghapusan drag penalty, kenaikan $kappa$ menjadi 6, dan pengurangan posture penalty menjadi 0,2 membalik urutan ini. Peran gait prior diperiksa tanpa drag penalty dan dengan posture penalty 0,2. PPO from scratch hanya mencapai 0,004 m pada 3,3 juta step, sedangkan PPO dari gait prior mencapai 0,21 sampai 0,22 m pada jumlah step yang sama.

#gb("kurva_v3")[Pelatihan pada HandEnv v3. (a) ARS hanya berjalan dengan gait prior dan reward akhir (garis hitam dan abu-abu untuk dua seed). (b) PPO dengan gait prior naik secara bertahap, dan kurva lanjutan dimulai dari policy tahap sebelumnya. (c) Reward episode 10 s sebelum perbaikan, ketika diam lebih menguntungkan daripada berjalan.] <fig-kurva>

=== Hasil pada empat kondisi
@tab-v3 dan @fig-v3 menyajikan hasil utama. Gait prior tanpa pembelajaran hampir tidak berpindah, dengan jarak tertinggi 0,11 m. Pembelajaran di atas gait yang sama menghasilkan 1,65 m pada ARS residual dan 1,07 m pada PPO speed-robust di proxy hard. Gait prior dengan demikian berperan sebagai titik awal exploration, bukan sebagai penyumbang jarak.

#figure(tabel((1fr, auto, auto, auto, auto, auto, auto), ([Policy], [Ideal], [Proxy], [Proxy v3], [Proxy hard], [Beban], [$R$ (°)]), rata: center,
  [Gait prior saja], [−0,19 ± 0,08\ (19%)], [0,04 ± 0,09\ (3%)], [0,11 ± 0,17\ (5%)], [0,06 ± 0,03\ (0%)], [0,14], [22,0],
  [ARS residual, seed 0], [0,17 ± 0,43\ (19%)], [0,59 ± 0,55\ (3%)], [1,26 ± 0,76\ (4%)], [*1,65 ± 0,06*\ (0%)], [0,36], [49,6],
  [ARS residual, seed 1], [0,30 ± 0,18\ (0%)], [0,52 ± 0,58\ (3%)], [1,17 ± 0,65\ (1%)], [1,64 ± 0,06\ (0%)], [0,30], [44,7],
  [PPO robust, seed 0], [−0,05 ± 0,02\ (100%)], [0,22 ± 0,44\ (3%)], [1,02 ± 0,80\ (3%)], [0,74 ± 0,09\ (0%)], [0,24], [28,3],
  [PPO robust, seed 1], [−0,07 ± 0,02\ (100%)], [0,16 ± 0,38\ (0%)], [1,11 ± 0,78\ (1%)], [0,75 ± 0,09\ (0%)], [0,24], [28,1],
  [PPO robust, seed 2], [−0,05 ± 0,02\ (100%)], [0,19 ± 0,45\ (0%)], [1,22 ± 0,77\ (0%)], [0,78 ± 0,08\ (0%)], [0,23], [27,9],
  [PPO speed-robust], [−0,05 ± 0,03\ (100%)], [0,58 ± 0,56\ (34%)], [*1,67 ± 0,35*\ (2%)], [1,07 ± 0,09\ (0%)], [0,24], [27,7],
  catatan: [Kolom ideal dan proxy memakai 32 episode, proxy v3 dan proxy hard 256 episode. Beban dan command range total $R$ berlaku pada proxy hard. $R$ pada ARS residual mencakup gait prior dan koreksinya, dan dihitung dari 32 episode.]),
  caption: [Jarak 20 s (m) dan persentase jatuh policy v3 pada action scale pelatihan 0,55 rad.]) <tab-v3>

Urutan ARS dan PPO bergantung pada kondisi. Pada proxy v3, PPO speed-robust lebih jauh 0,41 m daripada ARS seed 0 (CI 95% 0,31 sampai 0,52 m) dan 0,50 m daripada ARS seed 1 (0,41 sampai 0,58 m). Pada proxy hard, kedua seed ARS lebih jauh 0,57 sampai 0,59 m, dengan CI 95% yang seluruhnya di atas 0,56 m. CI ini hanya mencakup variasi episode. PPO speed-robust hanya memiliki satu seed, sedangkan tiga seed PPO robust menempuh 1,02 sampai 1,22 m pada proxy v3, sehingga keunggulan PPO di kondisi tersebut belum tentu bertahan pada pelatihan lain. Policy lama tidak bertahan pada kondisi ini. PPO v2 hanya menempuh 0,06 m pada proxy v3 dan 0,00 m pada proxy hard, sedangkan C2 jatuh pada 88% dan 100% episode.

#gb("v3")[Jarak policy v3 pada empat kondisi. Error bar menunjukkan CI 95% rata-rata dari bootstrap, dan angka di dekat batang menunjukkan persentase episode jatuh. PPO robust diwakili oleh seed 2.] <fig-v3>

Semua policy v3 buruk pada kondisi ideal. Keempat policy PPO jatuh pada 100% episode, dan ARS residual seed 0 pada 19%. Penyebabnya adalah amplitudo. Tanpa backlash, seluruh command range 27 sampai 31° sampai ke sendi, lebih besar daripada batas jatuh yang dibahas pada @sec-efektif. Ketika skalanya diturunkan menjadi 0,25 rad, PPO speed-robust dan PPO robust seed 2 tidak lagi jatuh pada kondisi ideal dan menempuh 0,76 dan 0,55 m. Jarak ini tetap jauh di bawah PPO v2, sehingga policy v3 bukan pengganti yang lebih baik di segala kondisi.

=== Arah gerak dan keterulangan evaluasi <sec-ulang>
Reward hanya menghargai kemajuan pada sumbu x, sehingga gait tidak dijaga tetap lurus (@tab-arah). Pada proxy v3, median perubahan heading mencapai 45 sampai 96° dalam 20 s, dan simpangan samping 0,65 sampai 0,94 m. Pada proxy hard, perubahan heading hanya 9 sampai 31°.

#figure(tabel((1.5fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), ([Policy], [Proxy v3\ Euclidean (m)], [Proxy v3\ samping (m)], [Proxy v3\ heading (°)], [Proxy hard\ Euclidean (m)], [Proxy hard\ samping (m)], [Proxy hard\ heading (°)]), rata: center,
  [ARS residual, seed 0], [1,65], [0,72], [79], [1,69], [0,35], [13],
  [ARS residual, seed 1], [1,64], [0,94], [76], [1,64], [0,09], [27],
  [PPO robust, seed 0], [1,38], [0,65], [96], [0,89], [0,47], [31],
  [PPO robust, seed 1], [1,53], [0,78], [88], [0,84], [0,38], [17],
  [PPO robust, seed 2], [1,59], [0,74], [59], [0,88], [0,40], [21],
  [PPO speed-robust], [1,84], [0,67], [45], [1,14], [0,38], [9],
  catatan: [Jarak Euclidean dan simpangan samping mutlak adalah rata-rata, sedangkan perubahan heading mutlak adalah median, dari 256 episode. Perubahan diukur dari awal sampai akhir episode atau saat jatuh.]),
  caption: [Arah gerak policy v3 pada proxy v3 dan proxy hard.]) <tab-arah>

Belokan ini menjelaskan standar deviasi yang besar pada proxy v3. Pada keenam policy, korelasi jarak maju dengan perubahan heading mutlak berkisar −0,81 sampai −0,94 (@fig-heading\b). Episode berjarak pendek dengan demikian terutama adalah episode yang berbelok, bukan yang jatuh atau berhenti.

Belokan juga memperbesar nondeterminisme. Evaluasi yang sama persis, dengan mesin, policy, dan random key yang sama, tidak menghasilkan jarak yang identik pada satu episode pun. Pada ARS residual seed 0 di proxy v3, jarak per episode berubah rata-rata 0,83 m, walaupun rata-rata 32 episode hanya bergeser dari 1,14 menjadi 1,06 m (@fig-heading\a). Memberi gangguan awal $10^(-6)$ rad pada sudut sendi menghasilkan perubahan yang serupa (0,75 m). Pada proxy hard, gangguan yang sama hanya mengubah jarak 0,04 m. PPO speed-robust lebih stabil, dengan perubahan 0,06 m pada proxy v3. Pola ini cocok dengan sistem kontak yang peka terhadap kondisi awal. Perbedaan pembulatan pada eksekusi paralel GPU diduga menjadi pemicunya, lalu dinamika kontak membesarkannya menjadi arah jalan yang berbeda. Kami tidak menelusuri operasi yang memicunya.

Pada evaluasi 32 episode di waktu dan mesin yang berbeda, rata-rata ARS seed 0 pada proxy v3 bervariasi dari 1,06 sampai 1,37 m. Karena itu, @tab-v3 memakai 256 episode untuk kedua kondisi terberat, dan perbandingan per episode pada proxy v3 tidak boleh ditafsirkan sebagai pasangan yang terkendali penuh.

#gb("heading")[Keterulangan dan arah gerak pada proxy v3. (a) Jarak 32 episode pada dua evaluasi yang identik. Garis putus menandai hasil yang sama. (b) Jarak maju terhadap perubahan heading pada 256 episode.] <fig-heading>

@fig-film memperlihatkan satu siklus gait dari ARS residual dan PPO speed-robust pada proxy hard.

#gb("film")[Satu siklus gait (0,5 s) pada proxy hard, diambil setelah 10 s berjalan. Arah jalan ke kanan, dan garis titik menandai posisi telapak pada 0 ms.] <fig-film>

== Effective range dan jendela backlash <sec-efektif>
Pada action scale tetap 0,55 rad, setiap policy PPO hanya berjalan pada jendela backlash yang sempit (@fig-efektif\a). PPO speed-robust gagal pada backlash 0 sampai 9°, mencapai 1,69 m pada 12°, lalu turun menjadi 0,30 m pada 21°. Policy ini justru memerlukan backlash, karena tanpa backlash gerak jarinya terlalu besar dan tangan terjungkal. ARS residual berperilaku lain, dan kedua seed-nya tidak sama. Seed 0 menempuh 0,65 sampai 1,49 m pada seluruh backlash 0 sampai 21°, dengan paling banyak 16% episode jatuh. Seed 1 mencapai 2,11 m pada 9°, tetapi hanya 0,12 m pada 3° dan mundur 0,16 dan 0,14 m pada 15 dan 18°. Pada sweep ini backlash kedelapan servo dibuat sama, sedangkan pada proxy hard nilainya diundi per servo dan seed 1 tetap menempuh 1,64 m. ARS residual dengan demikian jarang jatuh, tetapi jaraknya belum tentu bertahan pada setiap pola backlash.

Perubahan action scale menggeser jendela PPO (@fig-efektif\b). Bila jarak digambar terhadap effective range $e = R - b$, titik dari semua skala dan backlash bertemu pada satu garis selama $e < 18°$ (@fig-efektif\c). Untuk PPO speed-robust, regresinya adalah
$ D = "0,126" thin e - "0,33" quad (R^2 = "0,98", space n = 18), $ <eq-garis>
dengan $D$ dalam meter dan $e$ dalam derajat. Policy PPO robust seed 2 menghasilkan kemiringan yang hampir sama, yaitu 0,127 m per derajat ($R^2 = "0,96"$, $n = 16$). Korelasi peringkat jarak terhadap $e$ sebesar 0,99 dan 1,00, sedangkan terhadap skala saja hanya 0,35 dan 0,43. Pada frekuensi 2 Hz, kemiringan tersebut setara dengan 3,2 mm langkah per siklus untuk setiap derajat effective range.

#gb("efektif")[Jendela backlash pada proxy v3. (a) Jarak terhadap backlash pada skala tetap. (b) Jarak PPO speed-robust pada enam action scale. (c) Enam puluh sel dari dua policy PPO terhadap effective range. Daerah abu-abu menandai $e > 18°$, tempat policy berjalan jauh atau jatuh.] <fig-efektif>

Di atas 18° hubungan ini terputus. Sebagian sel masih menempuh 1,7 sampai 2,0 m, terutama pada backlash 15 sampai 18°, sedangkan sebagian besar lainnya jatuh. Effective range dengan demikian menentukan jarak sebelum batas jatuh, tetapi tidak menentukan letak batas itu sendirian.

=== Pengujian pada seed yang tidak dipakai
Garis pada @eq-garis disusun dan dinilai pada policy yang sama. Agar tidak sirkular, garis itu dibekukan lalu dipakai untuk menaksir jarak PPO robust seed 0 dan 1 pada 30 sel baru (@fig-aturan\a). Pada 14 sel dengan $e < 18°$, error mutlak rata-ratanya 0,24 m dan terbesar 0,65 m, dan taksirannya hampir selalu terlalu tinggi (bias 0,23 m). Bentuk hubungannya bertahan. Regresi pada tiap seed menghasilkan kemiringan 0,112 dan 0,123 m per derajat ($R^2$ 0,91 dan 0,86). Nilai mutlaknya tidak bertahan, sehingga garis ini dapat dipakai untuk membandingkan skala pada satu policy, tetapi tidak untuk meramalkan jarak policy lain.

Batas jatuh juga tidak setajam 18°. Kedua seed gagal bergerak maju pada $e$ sekitar 18,5° dengan backlash 6°, tetapi masih menempuh 1,69 dan 1,85 m pada $e$ sekitar 21° dengan backlash 15°. Pada kondisi yang berbeda, garis itu juga meleset. Untuk PPO speed-robust di proxy hard, taksirannya tepat pada skala 0,45 dan 0,55 rad (error kurang dari 0,05 m), tetapi terlalu tinggi 0,18 dan 0,31 m pada skala 0,50 dan 0,65 rad.

#gb("aturan")[Pengujian pada PPO robust seed 0 dan 1, yang tidak dipakai untuk menyusun garis maupun aturan. (a) Jarak terhadap effective range beserta garis dari PPO speed-robust. (b) Jarak pada skala tetap 0,55 rad dan pada skala uji (0,45; 0,55; atau 0,65 rad) yang terdekat dengan $c^*$ dari @eq-skala.] <fig-aturan>

=== Pengaruh skala terhadap perbandingan metode
Action scale juga menjelaskan selisih ARS dan PPO. ARS residual memakai rentang total 45 sampai 50° pada proxy hard, sedangkan PPO hanya 28°. Ketika skala PPO speed-robust dinaikkan dari 0,55 menjadi 0,75 rad tanpa pelatihan ulang, jaraknya naik dari 1,06 m menjadi 1,69 ± 0,08 m tanpa jatuh (32 episode), setara dengan ARS residual. Kenaikan serupa terjadi pada PPO robust seed 0 dan 2, yang mencapai 1,65 ± 0,59 dan 1,40 ± 0,61 m dengan 3% episode jatuh. Keunggulan ARS pada @tab-v3 karena itu sebagian besar dapat dijelaskan oleh amplitudo perintah yang lebih besar, tanpa perlu mengandaikan keunggulan algoritme.

Kenaikan skala ini tidak gratis. Pada proxy v3, yang backlash-nya lebih kecil, skala 0,75 rad menjatuhkan PPO speed-robust pada 97% episode dan menyisakan jarak 0,03 m. Skala yang baik pada satu tingkat backlash dapat merusak pada tingkat lain.

== Isi policy <sec-isi>
Analisis PPO speed-robust menunjukkan ketergantungan yang kuat pada clock (@fig-xai). Clock menyumbang 55,1% gradient sensitivity output, dan pengacakannya mengurangi jarak 1,54 m serta membuat 69% episode jatuh. Action terakhir, sudut sendi, dan kecepatan sendi juga bermakna. Giroskop, akselerometer, dan gravitasi tidak memberi perubahan yang bermakna.

Dua pemeriksaan lain mendukung temuan ini. Pertama, action PPO robust seed 2 dirata-ratakan per fase clock dari 128 episode menjadi tabel 25 step, lalu diputar ulang tanpa sensor. Tabel tersebut menempuh 1,40 m pada proxy v3 dan 1,32 m pada proxy hard, lebih jauh daripada policy aslinya (1,22 dan 0,78 m pada 256 episode yang sama). Kedua, kesalahan sensor tetap dapat merusak gait walaupun sensor keseimbangan sedikit membantu (@tab-sensor). Akselerometer dalam satuan yang salah adalah kesalahan yang paling merugikan.

#gb("xai", w: 94%)[Isi policy PPO speed-robust pada proxy v3. (a) Pembagian gradient sensitivity. (b) Perubahan jarak ketika satu kelompok input diacak, dengan CI 95%. Batang putih menandai selang yang memuat nol.] <fig-xai>

#figure(tabel((1fr, auto, auto, auto), ([Kesalahan yang disimulasikan], [Perubahan jarak (m)], [CI 95% (m)], [Jatuh]), rata: center,
  [Akselerometer dalam m/s², bukan g], [−1,24], [−1,38 sampai −1,09], [0%],
  [IMU terpasang terbalik 180°], [−0,53], [−0,69 sampai −0,37], [0%],
  [Kecepatan sendi tiga kali lipat], [−0,42], [−0,72 sampai −0,13], [9%],
  [Fase clock bergeser 90°], [−0,12], [−0,32 sampai 0,09], [3%],
  [Kalibrasi semua servo bergeser 5°], [−0,07], [−0,30 sampai 0,17], [6%]),
  caption: [Pengaruh kesalahan sensor terhadap PPO speed-robust pada proxy v3 (jarak tanpa kesalahan 1,61 m).]) <tab-sensor>

== Batas kecepatan
Pada proxy v3, PPO speed-robust melangkah 40,7 mm per siklus pada 2 Hz. Mempercepat clock tanpa pelatihan ulang tidak menaikkan jarak. Pada proxy v3 jaraknya turun dari 1,57 m pada 2,0 Hz menjadi 0,71 m pada 2,5 Hz dan 0,65 m pada 3,0 Hz. Sebagai perbandingan, PPO v2 pada simulasi ideal melangkah 35,8 mm per siklus pada 4,55 Hz. Jarak 3,27 m di simulasi ideal dengan demikian berasal dari frekuensi yang lebih tinggi, bukan dari langkah yang lebih panjang.
