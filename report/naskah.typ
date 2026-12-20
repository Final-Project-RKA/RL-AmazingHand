// Kompilasi: typst compile --font-path fonts naskah.typ
#import "templat.typ": naskah, tabel
#import "diagram.typ" as dg
#let gb(nama, w: 100%, ket) = figure(image("figures/" + nama + ".pdf", width: w), caption: ket)
#let dgr(isi, ket) = figure(dg.muat(isi), kind: image, caption: ket)
#let nama = (gao2026: "Gao et al.", sasaki2025: "Sasaki et al.", tan2018: "Tan et al.", hwangbo2019: "Hwangbo et al.", mania2018: "Mania et al.", silver2018: "Silver et al.", johannink2019: "Johannink et al.", iscen2018: "Iscen et al.", kumar2021: "Kumar et al.", he2025: "He et al.", fey2025: "Fey et al.", masuda2022: "Masuda dan Takahashi", hollenstein2024: "Hollenstein et al.", he2016: "He et al.")
#let oleh(k) = [#nama.at(str(k))~#cite(k)]
#let klip = math.op("clip")
#let tk = [tidak]

#show: naskah.with(
  judul: [Lokomosi Jari Tangan Robot Berbiaya Rendah dengan _Reinforcement Learning_: Pengaruh _Backlash_ terhadap _Sim-to-Real Gap_],
  pendek: "Lokomosi Jari Tangan Robot Berbiaya Rendah dengan Reinforcement Learning",
  penulis: ("Rasya Arya Ramadhan", "Benedictus Ryu Gunawan", "Hilal Tsabituls Azmi", "Firdaus Mangkona", "Muhammad Irzam Hafis Fabiansyah"),
  penulis-pendek: "R. A. Ramadhan et al.",
  afiliasi: [Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia],
  kata-kunci: ([Reinforcement learning], [Lokomosi tangan robot], [Sim-to-real transfer], [Backlash], [Residual policy], [Central pattern generator]),
  abstrak: [Tangan robot berbiaya rendah memiliki backlash yang sebanding dengan amplitudo gerak sendinya, sehingga policy lokomosi dari simulasi mudah gagal pada perangkat nyata. Penelitian ini melatih AmazingHand, tangan empat jari dengan delapan servo hobi, untuk berjalan di atas ujung jarinya dengan Augmented Random Search (ARS) linear dan Proximal Policy Optimization (PPO), dengan central pattern generator (CPG) sebagai baseline. Pada simulasi ideal, kedua metode berjalan lebih jauh daripada CPG, tetapi pada tangan nyata hanya CPG yang teramati melangkah. Ketika backlash, delay, dan rate limit dimodelkan di simulator, policy lama berhenti dan pembelajaran dari pose berdiri gagal. Pembelajaran berhasil bila dimulai dari gait CPG. Pada kondisi simulasi terberat dengan backlash 15 sampai 18° di sendi, ARS residual menempuh 1,65 m dalam 20 s dan PPO terbaik 1,07 m. Jarak PPO naik hampir linear terhadap command range dikurangi backlash sampai batas jatuh. Menaikkan action scale dari 0,55 menjadi 0,75 rad membuat PPO yang sama mencapai 1,69 m, tetapi skala tersebut menjatuhkan 97% episode pada backlash yang lebih kecil. Skala karena itu harus disesuaikan dengan backlash. Aturan skala yang diusulkan membantu dua seed yang tidak dipakai untuk menyusunnya pada backlash 9 sampai 18°, dan gagal pada 6°. Policy terbaru belum diuji pada tangan nyata, sehingga seluruh jarak tersebut berlaku untuk simulasi.],
)

= Pendahuluan <sec-pendahuluan>
== Latar belakang
Tangan robot umumnya dirancang untuk memegang benda, sedangkan perpindahan dikerjakan oleh lengan atau roda yang membawanya. Pembagian ini membatasi jangkauan tangan. Tangan yang mampu berjalan di atas jarinya sendiri dapat mengambil benda di luar jangkauan lengan, dan gagasan tersebut telah ditunjukkan oleh tangan yang dapat dilepas, merangkak, lalu mengambil beberapa benda @gao2026. Rancangan semacam itu dibuat khusus untuk merangkak. Pertanyaannya adalah apakah tangan murah yang tidak dirancang untuk berjalan dapat mempelajari lokomosi melalui perangkat lunak saja.

AmazingHand @amazinghand adalah contoh yang sesuai untuk pertanyaan tersebut. Tangan ini dicetak tiga dimensi dan digerakkan oleh delapan servo hobi pada versi yang kami pakai. Sifat yang membuatnya murah juga membuatnya sulit dikendalikan. Sambungan bola dan roda gigi memiliki backlash beberapa derajat, servo bergerak lambat dan terlambat menerima perintah, dan ujung jari hanya terangkat beberapa milimeter di sekitar pose berdiri. Tumpuannya juga tidak simetris karena tiga jari menghadap ke depan dan satu ibu jari ke belakang.

Reinforcement learning menawarkan cara menemukan gerak tanpa merancang urutan kontak secara manual @kober2013. Simulasi paralel pada GPU memungkinkan pengumpulan jutaan step dalam hitungan menit atau jam @freeman2021 @rudin2021. Keterampilan yang diperoleh lalu dipindahkan ke robot, dan keberhasilannya bergantung pada seberapa baik simulator mewakili perangkat nyata @tan2018 @hwangbo2019 @zhao2020.

== Kesenjangan penelitian
Banyak keberhasilan sim-to-real transfer dilaporkan pada legged robot yang backlash-nya kecil dibandingkan amplitudo gerak sendi. Pada tangan berbiaya rendah, backlash dapat sama besar dengan seluruh amplitudo perintah. Tiga hal belum terjawab pada keadaan ini.

Pertama, belum ada ukuran sederhana yang menyatakan kapan suatu policy lokomosi berhenti bekerja akibat backlash dan kapan policy itu dapat diselamatkan dengan mengubah action scale. Kedua, perbandingan antara random search linear dan neural network jarang dilakukan pada robot yang gerak kecilnya tidak menghasilkan sinyal reward. Ketiga, studi lokomosi tangan sebelumnya menunjukkan bahwa gerak dapat dipindahkan ke robot nyata @sasaki2025, tetapi penyebab kegagalan transfer pada tangan berbiaya rendah belum diuraikan secara kuantitatif.

== Motivasi
Penelitian ini berangkat dari kegagalan. Policy ARS dengan reward gentle kami menempuh 2,19 m dalam 20 s pada simulasi ideal, dan policy PPO menempuh 3,27 m. Ketika dijalankan pada tangan nyata, keduanya tidak berjalan. Gait osilator sederhana yang hanya menempuh 0,83 m di simulasi justru mampu melangkah, meskipun lambat. Urutan metode di simulasi ideal dengan demikian tidak meramalkan urutan di perangkat nyata. Memahami pembalikan ini lebih berguna daripada menambah jarak tempuh di simulasi ideal.

== Kontribusi
Kontribusi penelitian ini adalah sebagai berikut.
+ Environment HandEnv untuk lokomosi ujung jari AmazingHand, dengan rantai aktuator yang memuat delay, rate limit, dan backlash berdasarkan pengukuran perangkat, serta empat kondisi evaluasi bertingkat.
+ Evaluasi CPG, ARS, dan PPO dengan metrik dan himpunan evaluasi yang sama, termasuk analisis kegagalan setiap metode. Q-learning tabular dipakai sebagai pemeriksaan terpisah, yaitu apakah feedback IMU berguna bagi gait yang sudah di-tuning.
+ Bukti dalam simulasi bahwa pembelajaran dari pose berdiri gagal di bawah backlash besar, sedangkan pembelajaran yang dimulai dari gait prior berhasil, baik sebagai residual policy linear maupun sebagai neural network hasil behaviour cloning.
+ Konsep effective range, yaitu command range dikurangi backlash, yang menjelaskan jarak policy PPO sampai batas jatuh dan menghasilkan aturan empiris untuk action scale. Aturan ini diuji pada dua seed yang tidak dipakai untuk menyusunnya, tetapi hanya di simulasi.
+ Penjelasan atas isi policy melalui analisis frekuensi, nilai Shapley, sensitivitas, dan permutasi.

Naskah ini disusun sebagai berikut. @sec-pustaka membahas penelitian terdahulu. @sec-metode menjelaskan robot, environment, dan metode. @sec-hasil menyajikan hasil, @sec-pembahasan membahas maknanya, dan @sec-kesimpulan menutup naskah.

= Tinjauan pustaka <sec-pustaka>
== Lokomosi pada tangan robot
Tangan sebagai robot berjalan masih jarang diteliti. #oleh(<gao2026>) merancang tangan simetris yang dapat dilepas dari lengan, merangkak, dan memegang benda dari dua sisi. Kemampuan merangkaknya bertumpu pada rancangan jari dan penempatan jari yang dioptimasi. #oleh(<sasaki2025>) lebih dekat dengan penelitian ini. Mereka memakai deep reinforcement learning untuk menghasilkan gerak maju dan berputar pada avatar berbentuk tangan, lalu memastikan bahwa gerak maju dapat direproduksi pada robot nyata. Penelitian kami memakai tangan yang tidak dirancang untuk berjalan dan menempatkan kegagalan transfer sebagai objek analisis.

== Pembangkitan gait dan reinforcement learning
CPG menghasilkan gerak berirama dari osilator berparameter sedikit dan banyak dipakai pada legged robot @ijspeert2008. Dalam bentuk open-loop, CPG tidak menanggapi gangguan dan parameternya harus di-tuning. Q-learning @watkins1992 dapat menambahkan tanggapan tersebut, tetapi bentuk tabularnya memerlukan state space dan action diskret.

Untuk kendali kontinu, ARS @mania2018 menunjukkan bahwa policy linear yang dicari dengan perturbation acak dapat bersaing dengan metode policy gradient. Evolution strategies bekerja dengan prinsip serupa dan mudah diparalelkan @salimans2017. PPO @schulman2017 menjadi pilihan umum untuk neural network, dan pada simulasi paralel besar mampu melatih legged robot dalam hitungan menit @rudin2021. Hasil reinforcement learning sensitif terhadap random seed dan rincian implementasi @henderson2018, sehingga perbandingan memerlukan beberapa seed dan protokol evaluasi yang sama.

Pengetahuan awal tentang gait dapat digabungkan dengan pembelajaran. #oleh(<iscen2018>) membiarkan policy memodulasi pembangkit lintasan. Residual policy learning @silver2018 @johannink2019 menambahkan koreksi yang dipelajari pada pengendali yang sudah ada. Kedua gagasan memudahkan exploration karena pembelajaran tidak dimulai dari perilaku kosong.

Bentuk noise juga memengaruhi exploration. Noise yang diambil ulang setiap step menghasilkan gerak tersentak pada robot nyata, dan state-dependent exploration mengurangi masalah tersebut @raffin2022. Noise yang berkorelasi terhadap waktu juga memperbaiki exploration, baik pada metode off-policy @eberhard2023 maupun pada PPO @hollenstein2024. Temuan ini relevan bagi aktuator dengan dead band, karena perturbation kecil yang berganti arah setiap step mudah habis sebelum menggerakkan sendi.

== Sim-to-real transfer
Domain randomization melatih policy pada banyak versi simulator agar perangkat nyata menjadi salah satu variasinya @tobin2017 @peng2018. Pendekatan ini berhasil pada manipulasi dengan tangan robot @andrychowicz2020. Pada legged robot, #oleh(<tan2018>) menunjukkan pentingnya model aktuator dan delay, sedangkan #oleh(<hwangbo2019>) mempelajari model aktuator dari data.

Penelitian berikutnya memakai data nyata secara lebih langsung. #oleh(<kumar2021>) menambahkan modul yang menaksir kondisi lingkungan saat robot berjalan, sehingga policy menyesuaikan diri tanpa pelatihan ulang. #oleh(<fey2025>) melatih koreksi model aktuator dari data nyata tanpa sensor torsi, dan #oleh(<he2025>) melatih koreksi action agar simulator mendekati dinamika robot. Yang paling dekat dengan masalah kami adalah #oleh(<masuda2022>), yang memodelkan gear berasio tinggi pada robot humanoid kecil dan mengidentifikasi parameternya dari percobaan yang gagal. Penelitian kami tidak memakai adaptasi maupun identifikasi otomatis. Parameter aktuator ditetapkan dari pengukuran manual, dan penyesuaiannya hanya melalui satu bilangan, yaitu action scale.

Backlash sendiri telah lama dikaji dalam teori kendali @nordin2002. Dalam pustaka pembelajaran lokomosi yang kami telusuri, backlash umumnya menjadi bagian dari model aktuator dan tidak dianalisis tersendiri terhadap amplitudo perintah.

Masalah lain adalah reward. Agen dapat memperoleh reward tinggi tanpa menjalankan tugas yang dimaksud, suatu gejala yang disebut reward hacking @skalse2022. Gejala ini muncul beberapa kali dalam penelitian kami dan ternyata berkaitan erat dengan kondisi aktuator.

== Perbandingan pendekatan
@tab-pustaka membandingkan pendekatan yang paling relevan. Penelitian ini berbeda karena memusatkan perhatian pada backlash yang sebanding dengan amplitudo perintah, serta membandingkan policy linear dan neural network yang dimulai dari gait prior yang sama.

#figure(tabel((24%, 20%, 27%, 1fr), ([Penelitian], [Platform], [Pendekatan], [Kaitan dengan penelitian ini]),
  oleh(<gao2026>), [Tangan simetris yang dapat dilepas], [Optimasi penempatan jari yang dapat dibalik], [Lokomosi diperoleh dari rancangan khusus],
  oleh(<sasaki2025>), [Avatar berbentuk tangan], [Deep reinforcement learning], [Gerak maju tereproduksi pada robot nyata],
  oleh(<tan2018>), [Robot quadruped], [Model aktuator, delay, randomisasi], [Dasar pemodelan rantai aktuator],
  oleh(<hwangbo2019>), [Robot quadruped], [Model aktuator dari data], [Aktuator sebagai sumber sim-to-real gap],
  oleh(<kumar2021>), [Robot quadruped], [Adaptasi online terhadap kondisi lingkungan], [Alternatif bagi penyesuaian action scale manual],
  [#oleh(<fey2025>) dan #oleh(<he2025>)], [Robot quadruped berlengan dan humanoid], [Koreksi simulator dari data nyata], [Alternatif bagi parameter aktuator yang ditetapkan manual],
  oleh(<masuda2022>), [Humanoid kecil], [Model gear dan identifikasi sistem], [Transmisi sebagai sumber sim-to-real gap],
  oleh(<mania2018>), [Benchmark simulasi], [Random search policy linear], [Metode utama, 272 parameter],
  [#oleh(<silver2018>) dan #oleh(<johannink2019>)], [Manipulasi robot], [Koreksi di atas pengendali awal], [Dasar ARS residual],
  oleh(<iscen2018>), [Robot quadruped], [Modulasi pembangkit lintasan], [Gait berirama sebagai prior],
  [Penelitian ini], [AmazingHand, delapan servo hobi], [CPG, ARS, PPO, dan gait prior], [Backlash setara amplitudo perintah dan aturan action scale]),
  caption: [Perbandingan penelitian terdahulu dan posisi penelitian ini.]) <tab-pustaka>

= Material dan metode <sec-metode>
Penelitian berjalan dalam satu putaran yang melibatkan perangkat nyata (@fig-alur). Policy dilatih pada simulasi ideal dan diuji pada tangan nyata. Ketika gagal, penyebabnya diukur lalu dimasukkan kembali ke simulator. Subbab berikut mengikuti urutan tersebut.

#dgr(dg.alur)[Diagram alir penelitian. Kegagalan pada perangkat nyata mengarahkan penelitian ke pengukuran sim-to-real gap dan perancangan ulang environment.] <fig-alur>

== Platform robot dan model simulasi
AmazingHand adalah tangan robot terbuka dengan empat jari dan delapan servo @amazinghand. Setiap jari digerakkan oleh dua servo MG90S melalui sambungan bola. Bila kedua servo berputar berlawanan arah, jari melengkung dan ujungnya bergerak maju atau mundur. Bila keduanya berputar searah, ujung jari bergerak ke samping. Servo telah dimodifikasi agar melaporkan sudut poros. Pengendali ESP32-S3 membaca unit pengukuran inersia (IMU) GY-521 dan mengirim perintah servo melalui PCA9685 pada 50 Hz. Pada penelitian ini tangan berdiri di atas keempat ujung jarinya, dengan telapak menghadap lantai pada tinggi 10,4 cm (@fig-tangan).

#gb("tangan", w: 92%)[Model simulasi AmazingHand pada pose berdiri. Tiga jari menghadap arah jalan, sedangkan ibu jari menopang dari belakang. Telapak condong ke depan sekitar 21°. Pada (b), telunjuk tertutup oleh jari tengah.] <fig-tangan>

Model dijalankan pada MuJoCo @todorov2012 melalui MJX, sehingga ribuan salinan tangan dapat disimulasikan paralel pada GPU. Model memuat 34 badan, 33 sendi, 62 degrees of freedom, dan 8 aktuator posisi dengan gain $k_p = "6,0"$ N·m/rad serta batas torsi 0,18 N·m. Simulasi fisika memakai timestep 2 ms, dan policy bekerja setiap 10 substep (20 ms). Simulasi awal menjadi tidak terdefinisi setelah sekitar 85 step karena sendi pasif pada sambungan bola hampir tidak memiliki inersia. Penambahan armature sebesar $10^(-4)$ pada 24 sendi pasif menghilangkan masalah tersebut.

Kemampuan setiap jari diukur dengan telapak ditahan di udara (@fig-angkat). Pada action range ±0,5 rad, ujung jari paling tinggi naik 8 mm untuk telunjuk dan manis, 18 mm untuk jari tengah, dan 28 mm untuk ibu jari. Pose berdiri berada di dekat dasar busur gerak jari, sehingga gerak kecil hampir tidak mengangkat jari. Tangan ini karena itu cenderung berjalan dengan menggeser ujung jari, dan setiap kehilangan gerak pada transmisi langsung mengurangi langkah.

#gb("angkat", w: 64%)[Kenaikan ujung jari terhadap sudut lengkung, diukur dengan telapak ditahan di udara. Daerah abu-abu menandai action range bawaan.] <fig-angkat>

== Data <sec-data>
Reinforcement learning tidak memakai himpunan data berlabel yang tetap. Data berasal dari interaksi policy dengan simulator, dan dilengkapi oleh pengukuran tangan nyata yang menentukan parameter simulator. @tab-data merangkum sumber data yang digunakan.

#figure(tabel((25%, 1fr, 33%), ([Sumber], [Ukuran], [Kegunaan]),
  [Interaksi ARS], [6 juta step tiap seed (ideal); 15 juta step (gentle, ablation, residual)], [Update bobot linear],
  [Interaksi PPO], [20 juta step (tahap 1); 130 juta (v2); 9,8 sampai 13,1 juta tiap tahap lanjutan (v3)], [Update actor dan critic],
  [Interaksi Q-learning], [256 environment, 3000 keputusan tiap environment], [Pengisian tabel 11.907 nilai],
  [Demonstrasi CPG], [256 episode], [Behaviour cloning actor PPO],
  [Pengukuran perangkat], [Massa, delay, kecepatan servo, backlash, gain, dan pembacaan IMU saat diam], [Kondisi proxy dan rentang randomisasi],
  [Himpunan evaluasi], [32 episode berdurasi 20 s tiap policy dan kondisi, random key tetap; 256 episode untuk policy v3 pada proxy v3 dan proxy hard], [Angka utama pada @sec-hasil]),
  caption: [Sumber data penelitian. Satu step sama dengan 20 ms waktu robot.]) <tab-data>

Himpunan evaluasi berfungsi seperti data uji. Random key-nya sama untuk setiap policy dalam satu kelompok perbandingan, sehingga metode yang dibandingkan menghadapi kondisi awal dan parameter domain yang identik. Hal ini memungkinkan perbandingan berpasangan per episode.

== Environment HandEnv
=== Observasi dan action
Observasi hanya memuat besaran yang tersedia pada tangan nyata:
$ bold(s)_t = [bold(g)_t, space bold(omega)_t, space bold(f)_t \/ "9,81", space bold(q)_t - bold(q)_0, space "0,1" thin dot(bold(q))_t, space bold(a)_(t-1), space v^* \/ "0,05", space sin 2 pi f_c t, space cos 2 pi f_c t], $ <eq-obs>
dengan $bold(g)_t$ arah gravitasi pada kerangka IMU, $bold(omega)_t$ kecepatan sudut, $bold(f)_t$ percepatan, $bold(q)_t$ sudut delapan servo, $bold(q)_0$ pose berdiri, $bold(a)_(t-1)$ action terakhir, dan $v^* = "0,05"$ m/s perintah kecepatan. Vektor ini berisi 34 nilai. Dua suku clock berfrekuensi $f_c = 2$ Hz menjadikannya 36 nilai dan hanya dipakai pada varian B1 sampai D1 serta seluruh policy v3. Action $bold(a)_t in [-1,1]^8$ menyatakan simpangan target servo dari pose berdiri, dengan skala $c$ dalam radian.

=== Rantai aktuator
Target servo melewati tiga tahap sebelum mencapai sendi (@fig-lingkungan):
$ bold(q)^"ref"_t = klip(bold(q)_0 + c thin bold(a)_(t-tau), space bold(q)_min, space bold(q)_max), $ <eq-tunda>
$ bold(theta)_t = bold(theta)_(t-1) + klip(bold(q)^"ref"_t - bold(theta)_(t-1), space -v_max, space v_max), $ <eq-laju>
$ bold(q)^"cmd"_t = klip(bold(q)^"cmd"_(t-1), space bold(theta)_t - b/2, space bold(theta)_t + b/2). $ <eq-celah>
Parameter $tau$ adalah delay dalam step, $bold(theta)_t$ sudut poros servo, $v_max$ rate limit, dan $b$ lebar backlash ekuivalen di sendi, yaitu gabungan backlash roda gigi dan sambungan bola yang dinyatakan sebagai sudut target sendi. @eq-celah adalah model dead band yang lazim untuk backlash @nordin2002. Sendi baru bergerak setelah poros servo menghabiskan backlash.

#dgr(dg.lingkungan)[Diagram blok environment HandEnv. Kotak putus memuat rantai aktuator, dan garis putus menandai parameter yang diacak saat pelatihan. Pada kondisi ideal, rantai aktuator dinonaktifkan.] <fig-lingkungan>

Menurut @eq-celah, gerak periodik dengan rentang puncak ke puncak $R$ menghasilkan rentang sendi sebesar
$ e = max(R - b, space 0). $ <eq-efektif>
Besaran $e$ disebut effective range. Bila $R <= b$, sendi tidak bergerak sama sekali walaupun servo terus berputar (@fig-celah). Keadaan ini disebut backlash deadlock dan menjadi dasar analisis pada @sec-efektif.

#gb("celah")[Pengaruh backlash terhadap gerak sendi menurut @eq-celah. (a) Perintah yang lebih kecil dari backlash hilang seluruhnya. (b) Perintah yang lebih besar dari backlash tetap sampai, tetapi terpotong dan terlambat. (c) Rentang sendi berkurang sebesar backlash.] <fig-celah>

=== Reward dan akhir episode
Reward setiap step adalah
$ r_t = & 2 thin (klip(v_x, -kappa v^*, kappa v^*)) / v^* + "0,5" thin bb(1)_"tegak" + "0,5" thin u_z - bb(1)_"telapak" - w_r norm(bold(a)_t - bold(a)_(t-1))^2 - w_tau norm(bold(ell)_t)^2 \
  & + w_c C_t - w_d D_t - w_p norm(bold(q)_t - bold(q)_0)^2 - w_g max(g_x - "0,45", 0), $ <eq-imbalan>
dengan $v_x$ kecepatan maju telapak, $kappa$ batas kemajuan, $u_z$ komponen tegak sumbu IMU, $bold(ell)_t$ beban servo relatif terhadap batas torsi, $C_t$ kenaikan ujung jari saat mengayun, dan $D_t$ seretan ujung jari yang menyentuh lantai. Suku terakhir menghukum condong ke depan. Nilai bobot tiap eksperimen tercantum pada @tab-imbalan. Episode berakhir bila tinggi telapak kurang dari 4 cm, kemiringan melebihi 60°, simulasi divergen, atau waktu mencapai 1000 step (20 s). @fig-episode menunjukkan urutan satu episode.

Bentuk suku kemajuan dipilih setelah versi awal gagal. Versi tersebut membandingkan kecepatan sesaat dengan kecepatan perintah melalui fungsi Gauss. Diam berdiri memperoleh 1,694 per step, hampir sama dengan gait CPG terbaik sebesar 1,722, sehingga agen tidak punya alasan untuk berjalan. Dengan @eq-imbalan, nilainya menjadi 0,956 untuk berdiri dan 1,913 untuk berjalan.

#dgr(dg.episode)[Diagram alir satu episode pada HandEnv v3. Kolom kiri menunjukkan penyiapan, dan kolom kanan menunjukkan perulangan pada 50 Hz.] <fig-episode>

#figure(tabel((1fr, auto, auto, auto, auto, auto, auto, auto, auto), ([Eksperimen], $kappa$, $w_r$, $w_tau$, $w_c$, $w_d$, $w_p$, $w_g$, [$c$ (rad)]), rata: center,
  [ARS linear dan PPO tahap 1], [2], [0,05], [0,05], [0], [0], [0], [0], [0,50],
  [ARS gentle], [1], [0,50], [0,15], [0], [0], [0], [0], [0,50],
  [PPO v2], [2], [0,05], [0,05], [0], [0], [1,0], [0], [0,25],
  [Ablation A1], [1], [0,50], [0,15], [0], [0], [0], [0], [0,90],
  [Ablation A2 sampai D1], [1], [0,10], [0,05], [0,5], [0,5], [0], [0], [0,90],
  [v3 ronde 1], [1], [0,10], [0,05], [0], [0,5], [0,8], [2,0], [0,55],
  [v3 ronde 2 (reward akhir)], [6], [0,10], [0,05], [0], [0], [0,2], [2,0], [0,55]),
  caption: [Bobot reward dan action scale pada setiap kelompok eksperimen.]) <tab-imbalan>

== Sim-to-real gap dan kondisi evaluasi
Pengukuran tangan nyata menemukan lima perbedaan utama terhadap simulator. Massa nyata 0,343 kg, sedangkan model 0,400 kg. Perintah terlambat 20 sampai 60 ms. Kecepatan servo terbatas pada 5,3 sampai 11,3 #box[rad/s]. Backlash terukur 2 sampai 3° pada poros servo dan lebih dari 15° pada ujung jari. Gain servo turun saat berbeban, dan satu servo menunjukkan steady-state error 11,7°. Nilai tersebut membentuk empat kondisi evaluasi dan rentang domain randomization @tobin2017 @peng2018 pada @tab-kondisi.

Istilah backlash pada naskah ini selalu berarti $b$ pada @eq-celah, yaitu dead band ekuivalen di sendi. Nilai $b$ tidak diukur langsung. Kedua pengukuran di atas hanya membatasinya dari bawah dan menunjukkan besarnya di ujung jari, sedangkan rentang 8 sampai 15° pada proxy adalah nilai yang dipilih di antara keduanya. Proxy hard memakai 15 sampai 18° untuk mewakili sambungan yang lebih longgar. Karena itu, angka backlash di bawah ini adalah parameter simulasi, bukan hasil ukur.

Urutan perancangan kondisi juga perlu diketahui. Proxy disusun setelah kegagalan pertama pada tangan nyata, sedangkan proxy v3 dan proxy hard disusun setelah C2 berjalan pada proxy tetapi gagal pada tangan nyata. Kedua kondisi terakhir dengan demikian dirancang setelah hasil nyata diketahui, sehingga kecocokannya dengan kegagalan lama bukan bukti yang independen.

#figure(tabel((1fr, auto, auto, auto, auto, auto), ([Parameter], [Ideal], [Proxy], [Proxy v3], [Proxy hard], [Training v3]), rata: center,
  [Massa (kg)], [0,400], [0,343], [0,343], [0,343], [0,31 sampai 0,42],
  [Backlash (°)], [0], [8 sampai 15], [8 sampai 15], [15 sampai 18], [6 sampai 18],
  [Delay (ms)], [0], [40], [40], [60], [20 sampai 60],
  [Rate limit (rad/step)], [tanpa batas], [0,18], [0,18], [0,11], [0,10 sampai 0,23],
  [$k_p$ (N·m/rad)], [6,0], [3,0], [3,0], [2,5], [2,0 sampai 6,0],
  [Batas torsi relatif], [1,0], [1,0], [1,0], [0,7], [0,6 sampai 1,0],
  [Gesekan], [1,2], [1,2], [0,7], [0,5], [0,4 sampai 1,2],
  [Pergeseran center of mass], [tidak], [tidak], [tidak], [tidak], [skala 4 mm],
  [Penenangan awal 0,2 s], [tidak], [tidak], [ya], [ya], [ya],
  [Sudut dibaca di poros servo], [tidak], [tidak], [ya], [ya], [ya],
  [Noise sudut (rad) dan IMU], [tidak], [tidak], [tidak], [tidak], [0,04 dan 0,03],
  catatan: [Pada kondisi ideal dan proxy, policy v3 tetap membaca sudut di poros servo sesuai pelatihannya.]),
  caption: [Kondisi evaluasi dan rentang randomisasi pelatihan reward akhir.]) <tab-kondisi>

HandEnv v3 menambahkan beberapa perbaikan yang ditemukan melalui pemeriksaan satu per satu. Tanpa penenangan awal, akselerometer membaca 3,50 g pada step pertama akibat benturan pendaratan. Setelah 10 step penenangan, pembacaannya 0,92 g dan mendekati tangan nyata yang membaca 0,98 g. Pengacakan gesekan lantai saja tidak berpengaruh (0,829 m berbanding 0,828 m), karena MuJoCo memakai nilai gesekan terbesar dari dua permukaan, sehingga gesekan harus diubah pada kedua permukaan. Potensiometer servo juga membaca sudut sebelum backlash, sehingga sensor simulasi dipindahkan ke poros servo.

== Metode pembangkitan gait
=== Central pattern generator
Central pattern generator (CPG) @ijspeert2008 menjadi baseline tanpa pembelajaran. Fase jari $i$ adalah $u_i = "frac"(f t + phi_i)$, dan perintah kedua servonya
$ h(u) = cases(1 - 2 u \/ d & "jika" u < d, -1 + 2 (u - d) \/ (1 - d) & "jika" u >= d), quad
  k_i = chi_i (A thin h(u_i) + beta), quad m_(i,1) = k_i + l_i, quad m_(i,2) = -k_i + l_i, $ <eq-cpg>
dengan $f$ frekuensi, $A$ amplitudo langkah, $d$ bagian siklus saat jari mendorong, $beta$ bias, $chi_i in {-1, 1}$ arah lengkung jari, dan $l_i$ gerak samping sinusoidal. Pola _pairs_ memasangkan telunjuk dengan jari manis serta jari tengah dengan ibu jari pada fase berlawanan. Pencarian terakhir mencakup 4320 gait dan menghasilkan $f = "2,25"$ Hz, $A = "0,15"$ rad, $d = "0,5"$, $beta = -"0,1"$ rad, dan gerak samping 0,2 rad. Pencarian terpisah atas 288 gait pada kondisi v3 menghasilkan gait prior dengan $f = "2,0"$ Hz, $A = "0,2"$ rad, $d = "0,75"$, tanpa bias, dan tanpa gerak samping.

=== Q-learning tabular sebagai pemeriksaan feedback
Q-learning @watkins1992 tidak diperlakukan sebagai pesaing ARS dan PPO, karena hanya mengatur tiga parameter CPG dari state yang kasar. Metode ini dipakai untuk menjawab satu pertanyaan, yaitu apakah input IMU membantu gait yang sudah di-tuning. Setiap 0,5 s agen memilih satu dari tujuh action, yaitu mempertahankan gait atau mengubah frekuensi, langkah, atau bias satu tingkat naik atau turun. State terdiri atas gravitasi $x$, gravitasi $y$, dan norma giroskop yang masing-masing dibagi tiga tingkat, serta tujuh tingkat frekuensi, tiga tingkat langkah, dan tiga tingkat bias, sehingga terdapat $3^5 times 7 = 1701$ state. Tabel diperbarui dengan
$ Delta Q(s, a) = alpha [r + gamma max_(a') Q(s', a') - Q(s, a)], quad alpha = "0,1", space gamma = "0,9", $ <eq-q>
dan $epsilon$ turun dari 0,5 ke 0,05. Pelatihan diulang dengan tiga seed, dengan dan tanpa input IMU.

=== Augmented Random Search
Augmented Random Search (ARS) @mania2018 mencari bobot policy linear $bold(a) = klip(bold(W) tilde(bold(s)), -1, 1)$, dengan $tilde(bold(s))$ observasi ternormalisasi. Setiap iterasi mencoba $N = 128$ random direction ke dua sisi, lalu memakai $n = 64$ direction terbaik:
$ Delta bold(W) = eta / (n thin sigma_R) sum_(k=1)^n (R^+_((k)) - R^-_((k))) thin bold(delta)_((k)), quad eta = "0,02", space nu = "0,03", $ <eq-ars>
dengan $sigma_R$ standar deviasi reward yang terpilih dan $nu$ besar perturbation. Satu iterasi memakai 256 episode berdurasi 10 s atau 128.000 step, sehingga 6 juta step hanya setara dengan sekitar 47 update bobot.

=== Proximal Policy Optimization
Proximal Policy Optimization (PPO) @schulman2017 dijalankan melalui Brax @freeman2021 dan memaksimumkan
$ L = bb(E)_t [min(rho_t hat(A)_t, klip(rho_t, 1 - epsilon_c, 1 + epsilon_c) hat(A)_t) - c_v (V(bold(s)_t) - hat(R)_t)^2 + c_e cal(H)(pi(dot | bold(s)_t))], $ <eq-ppo>
dengan $rho_t$ rasio probabilitas policy baru terhadap lama dan $hat(A)_t$ advantage dari generalized advantage estimation (GAE) @schulman2016. Tahap 1 terdiri atas empat percobaan awal. PPO v2 memakai action scale 0,25 rad, posture penalty, learning rate $10^(-4)$ dengan penyesuaian berbasis divergensi Kullback-Leibler (KL), serta menyimpan policy pada jarak evaluasi terbaik. @tab-hiper merinci hyperparameter.

#figure(tabel((23%, 1fr, 1fr), ([Komponen], [ARS], [PPO v2 dan v3]),
  [Environment paralel], [256 (128 direction, dua sisi)], [2048],
  [Panjang episode training], [500 step (10 s)], [1000 step (20 s)],
  [Data per update], [128.000 step], [327.680 step (20 × 512 × 32)],
  [Learning rate], [$eta = "0,02"$], [$10^(-4)$, adaptif dengan target KL 0,01],
  [Exploration], [weight perturbation $nu = "0,03"$], [Gauss lalu tanh, bobot entropy 0,001],
  [Discount factor], [tidak dipakai], [$gamma = "0,99"$ dan $lambda = "0,95"$],
  [Pembatas update], [64 dari 128 direction terbaik], [$epsilon_c = "0,3"$, gradient norm maksimum 1],
  [Pemilihan model], [bobot terakhir], [jarak evaluasi terbaik],
  [Waktu training], [34 menit (6 juta step), sekitar 95 menit (residual)], [11,9 jam (v2), 1,5 sampai 1,9 jam tiap tahap lanjutan v3]),
  caption: [Hyperparameter pelatihan.]) <tab-hiper>

== Arsitektur policy
@fig-arsitektur dan @tab-arsitektur menyajikan arsitektur dengan notasi yang mengikuti #oleh(<he2016>). Policy ARS hanya memiliki satu layer. Actor PPO memiliki empat hidden layer berisi 128 neuron, dan critic memiliki lima layer berisi 256 neuron. Keduanya memakai aktivasi swish. Enam belas output actor membentuk rata-rata dan skala distribusi action. Saat evaluasi hanya rata-rata yang dipakai.

#figure(tabel((1fr, auto, auto, auto, auto), ([Tahap], [ARS linear], [ARS residual], [Actor PPO], [Critic PPO]), rata: center,
  [Input], [34], [36], [36], [36],
  [Normalisasi], $mu, sigma$, $mu, sigma$, $mu, sigma$, $mu, sigma$,
  [Body], [tidak ada], [tidak ada], [\[fc, 128, swish\] × 4], [\[fc, 256, swish\] × 5],
  [Head], [fc, 8], [fc, 8], [fc, 16], [fc, 1],
  [Shortcut], [tidak ada], [gait CPG], [tidak ada], [tidak ada],
  [Output], [clip, 8], [jumlah, clip, 8], [tanh, 8], [1], table.hline(stroke: .5pt),
  [Parameter], [272], [288], [56.336], [272.897],
  [Operasi kali per step], [272], [288], [55.808], [271.616],
  catatan: [Jumlah parameter tidak memuat statistik normalisasi. PPO tahap 1 dan v2 memakai 34 input, sehingga actor-nya memiliki 56.080 parameter.]),
  caption: [Rincian layer. Kurung siku menyatakan satu blok layer, dan angka pengali menyatakan banyaknya pengulangan.]) <tab-arsitektur>

#dgr(dg.arsitektur)[Arsitektur policy dan value function. Angka di kiri kotak adalah ukuran output. Skip connection pada ARS residual membawa gait CPG yang hanya bergantung pada waktu. Critic hanya dipakai saat pelatihan.] <fig-arsitektur>

== Memulai pembelajaran dari gait prior <sec-prior>
Gait prior dimasukkan dengan dua cara. Pada ARS residual, gait ditambahkan langsung ke output policy:
$ bold(u)_t = klip(bold(g)(t) + klip(bold(W) tilde(bold(s))_t, -1, 1), space -1, space 1), $ <eq-residual>
dengan $bold(g)(t)$ perintah CPG dalam satuan action. Gagasannya sejajar dengan residual block pada ResNet (@fig-blok). ResNet mempelajari penyimpangan dari identity mapping, sedangkan policy ini mempelajari penyimpangan dari gait yang sudah ada, sebagaimana pada residual policy learning @silver2018 @johannink2019. Pada $bold(W) = bold(0)$ perilaku awal tepat sama dengan gait prior.

Pada PPO, gait disalin ke bobot actor melalui behaviour cloning. Actor dilatih meniru perintah CPG dari observasi yang akan dijumpainya saat pelatihan, dengan koefisien determinasi ($R^2$) lebih dari 0,99, kemudian PPO melanjutkan dari bobot tersebut. Kedua jalur ditunjukkan pada @fig-latih. PPO v3 dilatih dalam beberapa tahap. Jalur robust melanjutkan policy tahap awal dengan batas kemajuan $kappa = 6$ dan rentang randomisasi penuh, dengan tiga seed. Jalur speed-robust lebih dahulu berlatih dengan $kappa = 6$ pada rentang yang lebih sempit, kemudian rentangnya diperlebar.

#dgr(dg.banding-blok)[Kesejajaran antara (a) residual block ResNet dan (b) residual policy. Keduanya memindahkan bagian yang sudah diketahui ke skip connection dan hanya mempelajari koreksinya.] <fig-blok>

#dgr(dg.latih([@eq-ars], [@eq-ppo]))[Diagram alir pelatihan dengan gait prior untuk (a) ARS residual dan (b) PPO.] <fig-latih>

== Rancangan eksperimen dan analisis <sec-eksperimen>
Eksperimen disusun dalam empat tahap. Tahap pertama mengevaluasi CPG, ARS, dan PPO pada kondisi ideal, serta memeriksa kegunaan IMU melalui Q-learning. Karena step, action scale, dan reward ketiganya berbeda, hasil tahap ini juga disajikan pada jumlah step yang setara. Tahap kedua menguji enam varian ablation pada kondisi ideal dan proxy. Varian ditambahkan secara kumulatif, yaitu A1 (action range 0,9 rad), A2 (finger-lift reward), B1 (clock 2 Hz), C1 (delay dan rate limit), dan C2 (backlash, massa, $k_p$, dan noise), sedangkan D1 adalah PPO dengan konfigurasi C2. Bobot reward ikut berubah antarvarian (@tab-imbalan), dan C2 menambahkan empat faktor sekaligus. Ablation ini karena itu membandingkan konfigurasi, bukan mengukur pengaruh satu faktor. Tahap ketiga melatih ulang policy pada HandEnv v3, dari pose berdiri dan dari gait prior. Tahap keempat menyapu backlash, action scale, kesalahan sensor, dan input policy.

Metrik utama adalah jarak maju dalam 20 s, yaitu perpindahan sepanjang sumbu x. Untuk policy v3 juga dilaporkan perpindahan samping, jarak Euclidean, dan perubahan heading, karena reward tidak mengoreksi arah. Metrik pendamping adalah persentase episode jatuh, rata-rata beban servo relatif terhadap batas torsi, command range puncak ke puncak, dan frekuensi dominan perintah. Metrik dihitung oleh satu program yang sama dan tidak memakai reward pelatihan. Perbandingan dua policy dilakukan berpasangan per episode, dengan confidence interval (CI) 95% dari bootstrap dan uji peringkat bertanda Wilcoxon. Nilai ditulis sebagai rata-rata ± standar deviasi antarepisode, kecuali bila disebutkan antar-seed.

Interpretasi Q-learning memakai nilai Shapley @shapley1953 atas enam komponen state. Interpretasi PPO memakai gradient sensitivity output terhadap kelompok input dan permutation importance, yaitu perubahan jarak ketika satu kelompok input diacak antarepisode.

Pelatihan dan evaluasi memakai JAX 0.12.1, Brax 0.14.2, dan MuJoCo 4.0.1 pada GPU NVIDIA RTX 4060 Laptop dan RTX PRO 6000. Untuk naskah ini, beberapa evaluasi tambahan dijalankan pada RTX 4060 Laptop dengan program evaluasi yang sama. Evaluasi tersebut mencakup policy v3 dengan 256 episode pada proxy v3 dan proxy hard, pengulangan evaluasi yang identik, perpindahan samping dan heading, pengujian aturan action scale pada PPO robust seed 0 dan 1, serta policy v3 pada kondisi ideal dengan skala kecil. Tidak ada pelatihan tambahan. Hasil yang merugikan klaim kami, seperti sweep ARS residual seed 1 dan kegagalan aturan skala pada backlash 6°, dilaporkan bersama hasil lainnya.

#include "hasil.typ"
#include "pembahasan.typ"

#set heading(numbering: none)
= Ketersediaan data dan kode
Kode sumber, model robot, konfigurasi setiap eksperimen, dan berkas hasil tersedia di #link("https://github.com/Final-Project-RKA/RL-AmazingHand"). Skrip evaluasi tambahan dan pembuat gambar untuk naskah ini berada pada direktori `report`.

= Pernyataan penggunaan AI generatif
Selama penyusunan naskah ini, penulis menggunakan AI Generatif untuk merapihkan draf teks, serta memeriksa kesesuaian angka dengan berkas hasil. Grafik dibuat dari berkas hasil, dan gambar robot berasal dari render simulator. Tidak ada gambar, data, atau hasil yang dihasilkan oleh AI generatif. Setelah menggunakan alat tersebut, penulis meninjau dan menyunting isi naskah sesuai kebutuhan dan bertanggung jawab penuh atas isinya.

#bibliography("referensi.bib")
