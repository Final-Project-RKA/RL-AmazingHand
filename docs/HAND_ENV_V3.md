# Spesifikasi Teknis `HandEnv v3` — Environment Sim-to-Real AmazingHand

**File Implementasi Target:** [RL-AmazingHand/src/hand_env.py](file:///home/hilal/robooooot/FPPP_ML/RL-AmazingHand/src/hand_env.py) & [RL-AmazingHand/src/brax_env.py](file:///home/hilal/robooooot/FPPP_ML/RL-AmazingHand/src/brax_env.py)  
**Model Fisika:** [world_mjx.xml](file:///home/hilal/robooooot/FPPP_ML/RL-AmazingHand/RL-Assets-2026/world_mjx.xml) + [amazing_hand_mjx.xml](file:///home/hilal/robooooot/FPPP_ML/RL-AmazingHand/RL-Assets-2026/amazing_hand_mjx.xml)  
**Dokumen Acuan:** [PRD_TRAINING_SIM2REAL.md](file:///home/hilal/robooooot/FPPP_ML/FIRMWARE_ML/PRD_TRAINING_SIM2REAL.md), [PRD.md](file:///home/hilal/robooooot/FPPP_ML/FIRMWARE_ML/PRD.md), [ABLASI.md](file:///home/hilal/robooooot/FPPP_ML/FIRMWARE_ML/ABLASI.md)  
**Tanggal:** 2026-12-14

---

## 1. Mengapa `HandEnv v3` Dibutuhkan (Evolusi `v1` → `v2` → `v3`)

`HandEnv v3` **bukan** file environment terpisah, melainkan ekstensi *backward-compatible* pada `HandEnv` di [hand_env.py](file:///home/hilal/robooooot/FPPP_ML/RL-AmazingHand/src/hand_env.py). Seluruh parameter baru memakai nilai default yang mempertahankan perilaku `v1`/`v2` sehingga evaluasi model lama (`ars_gentle`, `abl_C2`, `ppo_v2_best`, `abl_D1`) tetap berjalan identik.

| Aspek | `HandEnv v1` (Baseline Awal) | `HandEnv v2` (Ablasi `C2`/`D1` & `ppo_v2`) | **`HandEnv v3` (Real-Ready Walking)** |
| :--- | :--- | :--- | :--- |
| **Kondisi awal `reset()`** | Langsung `mjx.forward` (`acc_z = +3.48 g` di step 0) | Sama (`acc_z = +3.48 g` di step 0) | **Opsi `settle_steps=10`** (`0.2 s` diam → `acc_z ≈ +0.92..+1.0 g`, cocok dengan `deploy_rl.py`) |
| **Aktuator & DR** | Ideal (`kp=6`, `delay=0`, `backlash=0`, `mass=0.40 kg`) | `delay`, `slew`, `backlash`, `mass`, `kp`, `jpos_noise`, `imu_noise` | **+ `friction` lantai** (`0.50–1.05`) & **`com_shift` telapak** (meniru COM & meja nyata) |
| **Reward stabilitas** | Progress + alive + upright − action_rate − torque − palm | + `w_clearance`, `w_drag`, `w_posture` | **+ `w_pitch`** (penalti condong depan berlebih saat `grav_x > 0.45`) & default v3 tanpa cheat `w_clearance` |
| **Koneksi ke `ppo_v2.py`** | Tidak ada `ppo_v2` | `ppo_v2.py` hanya terima `action_scale` & `w_posture` (env ideal) | **`add_env_args(ap)` penuh** di `brax_env.py`, dipakai bersama oleh `ars.py` dan `ppo_v2.py` |
| **Kontrak Observasi ESP32-S3** | 34-dim (`clock=None`) | 34-dim atau 36-dim (`clock_hz`) | **Tetap 36-dim (`clock_hz=2.0`) — firmware ESP32-S3 tidak perlu diubah** |

---

## 2. Arsitektur Alur `HandEnv v3` (`reset()` dan `step()`)

```mermaid
flowchart TD
    A["reset(key)"] --> B["Sample DR per episode:\ndelay, slew, backlash, mass, kp, friction, com_shift"]
    B --> C["Bangun mx = _model(dr)\ndengan mass, kp, friction, body_ipos baru"]
    C --> D["Set keyframe home + noise kecil\n(root qvel, ctrl)"]
    D --> E{"settle_steps > 0?"}
    E -- "Ya (v3: 10 step = 0.2 s)" --> F["Jalankan settle_steps x 10 mjx.step\ndengan ctrl = home_ctrl (diam tenang)"]
    E -- "Tidak (v1/v2)" --> G["mjx.forward saja"]
    F --> H["Bangun obs awal 36-dim\n(acc_z ≈ +0.92..+1.0 g, gyro ≈ 0)"]
    G --> H

    H --> I["step(state, action)"]
    I --> J["Clip action ke [-1, 1]\n& dorong ke delay ring buffer"]
    J --> K["target = clip(home_ctrl + action_scale * actions[delay])"]
    K --> L["Slew limit:\nservo = state.servo + clip(target - state.servo, ±slew)"]
    L --> M["Backlash deadband:\nctrl = clip(state.data.ctrl, servo ± backlash/2)"]
    M --> N["Simulasi fisika:\n10 x mjx.step(mx, data) @ 0.002 s = 0.02 s (50 Hz)"]
    N --> O["Hitung reward v3:\nprogress + alive + upright - rate - torque - palm - posture - pitch"]
    O --> P["Cek terminasi:\npalm_z < 0.04 m | up_z < 0.5 | diverged | step >= 1000"]
    P --> Q["Bangun obs berikut 36-dim (+ jpos_noise, imu_noise, clock)"]
```

---

## 3. Rincian Perubahan Kode pada `HandEnv` ([src/hand_env.py](file:///home/hilal/robooooot/FPPP_ML/RL-AmazingHand/src/hand_env.py))

### 3.1 Parameter Baru pada `HandEnv.__init__`

Tambahkan 4 argumen baru di akhir signature `__init__` (semua default non-aktif agar backward-compatible):

```python
class HandEnv:
    def __init__(self, command_range: tuple[float, float] = (TARGET_SPEED, TARGET_SPEED),
                 clock_hz: float | None = None, progress_cap: float = PROGRESS_CAP,
                 w_action_rate: float = W_ACTION_RATE, w_torque: float = W_TORQUE,
                 action_scale: float = ACTION_SCALE, w_clearance: float = 0.0,
                 w_drag: float = 0.0, delay: tuple[int, int] = (0, 0),
                 slew: tuple[float, float] | None = None,
                 backlash: tuple[float, float] = (0.0, 0.0),
                 mass: tuple[float, float] | None = None,
                 kp: tuple[float, float] | None = None,
                 jpos_noise: float = 0.0, imu_noise: float = 0.0,
                 w_posture: float = 0.0,
                 # --- Tambahan HandEnv v3 ---
                 settle_steps: int = 0,
                 friction: tuple[float, float] | None = None,
                 com_shift: float = 0.0,
                 w_pitch: float = 0.0) -> None:
```

Tambahkan juga lookup ID geom & body di `__init__` (sudah terverifikasi di [world_mjx.xml](file:///home/hilal/robooooot/FPPP_ML/RL-AmazingHand/RL-Assets-2026/world_mjx.xml)):
- `self.floor_geom = model.geom("lantai").id` *(ID = `0`, `geom_friction[0] = [1.0, 0.005, 0.0001]`)*
- `self.palm_body = model.body(HAND_BODY).id` *(import `HAND_BODY = "r_wrist_interface"` dari [scene.py](file:///home/hilal/robooooot/FPPP_ML/RL-AmazingHand/src/scene.py); ID = `1`, `body_mass[1] = 0.312 kg`, `body_ipos[1] = [-0.022, -0.007, 0.054]`)*

Ringkasan parameter baru:

| Parameter | Tipe & Default | Rekomendasi **v3** | Masalah Real-Hand yang Diatasi |
| :--- | :--- | :---: | :--- |
| `settle_steps` | `int = 0` | **`10`** (`0.2 s`) | Menghilangkan artefak impak kontak `acc_z = +3.48 g` pada `step 0` agar identik dengan `hold 10 step` di `deploy_rl.py`. |
| `friction` | `tuple[float, float] \| None = None` | **`(0.50, 1.05)`** | Gesekan meja nyata lebih licin daripada `1.0` tetap di `world_mjx.xml`. |
| `com_shift` | `float = 0.0` (meter) | **`0.012`** (`±1.2 cm`) | Distribusi massa nyata (`0.343 kg`, tinggi `12.3 cm`, `grav.x ≈ +0.35..+0.39`) lebih condong ke depan dibanding XML. |
| `w_pitch` | `float = 0.0` | **`0.5`** | Menghukum condong ke depan berlebih (`grav_x > 0.45`) agar policy tidak menarik 3 jari depan mundur serentak seperti `abl_D1`. |

---

### 3.2 Perbaikan `reset(key)` — Settled Reset (`settle_steps`)

#### Bukti Masalah pada `reset()` Lama
Dari pengukuran langsung sensor [world_mjx.xml](file:///home/hilal/robooooot/FPPP_ML/RL-AmazingHand/RL-Assets-2026/world_mjx.xml) vs log berdiri nyata ([ars_gentle_run.csv](file:///home/hilal/robooooot/FPPP_ML/FIRMWARE_ML/logs/ars_gentle_run.csv)):

| Kondisi | `gravity` `[x, y, z]` | `gyro` `[x, y, z]` | `acc / 9.81` `[x, y, z]` | Dampak ke Policy |
| :--- | :---: | :---: | :---: | :--- |
| **MuJoCo `step 0` (lama)** | `[+0.342, -0.096, -0.935]` | `[0.000, 0.000, 0.000]` | **`[-0.095, +0.040, +3.479]`** | Impak kontak palsu `+3.48 g` memicu tendangan awal `11°–49°` yang tidak pernah ada di robot nyata! |
| **MuJoCo setelah `10` step diam** | `[+0.374, -0.124, -0.919]` | `[-0.221, +0.210, -0.132]` | `[-0.381, +0.127, +0.918]` | Sudah turun ke `~0.92 g`, jauh lebih dekat ke kondisi robot berdiri. |
| **Robot nyata (`ars_gentle_run.csv` step 9)** | `[+0.316, -0.156, -0.936]` | `[-0.002, +0.000, +0.001]` | `[-0.330, +0.162, +0.980]` | Tenang `~0.98 g` karena `deploy_rl.py` menahan `HOME_CTRL` 10 step (`0.2 s`). |

#### Mekanisme `reset()` pada `HandEnv v3`
1. Sample `dr = self._draw_dr(k_dr)` **sebelum** settle agar proses penenangan memakai `mx = self._model(dr)` (massa, `kp`, gesekan, dan `com_shift` episode tersebut).
2. Jika `self.settle_steps > 0`:
   - Inisialisasi `data = self.home.replace(ctrl=self.home_ctrl)` lalu jalankan `jax.lax.fori_loop(0, self.settle_steps * self.substeps, lambda _, d: mjx.step(mx, d), data)`.
   - Baru tambahkan gangguan kecil `ROOT_VEL_NOISE` dan `CTRL_NOISE` (opsional lebih kecil, mis. `0.03 rad`) sesudah settle, lalu `data = mjx.forward(mx, data)` untuk memperbarui `sensordata`? **Catatan penting MJX:** hindari memanggil `mjx.forward` setelah `qpos` diubah paksa agar tidak menciptakan impak baru — cukup ubah `ctrl` & `qvel` kecil *sebelum* 1 substep terakhir (atau 1 policy step terakhir) sehingga `acc` tetap wajar di sekitar `~1 g`!
3. Set `servo = data.ctrl`, `actions = jnp.zeros((MAX_DELAY + 1, self.action_size))`, `step = 0`, lalu hitung `obs = self._obs(data, action, command, step, k_obs)`.
4. Jika `self.settle_steps == 0`, jalankan persis jalur lama agar hasil evaluasi `v1`/`v2` tetap 100% reproduksibel.

---

### 3.3 Perbaikan `_draw_dr(key)` & `_model(dr)` — Gesekan & Pergeseran COM

Tambahkan 2 entri pada dictionary `dr` di `_draw_dr(key)`:

```python
def _draw_dr(self, key: jax.Array) -> dict[str, jax.Array]:
    k = jax.random.split(key, 7)
    u = lambda i, r, shape=(): jax.random.uniform(k[i], shape, minval=r[0], maxval=r[1])
    # Pergeseran COM telapak: lebih bias ke +X (depan) sesuai kondisi robot nyata
    com_low = jnp.array([-0.6 * self.com_shift, -0.5 * self.com_shift, -0.8 * self.com_shift])
    com_high = jnp.array([1.25 * self.com_shift, 0.5 * self.com_shift, 0.8 * self.com_shift])
    com_delta = (jax.random.uniform(k[6], (3,), minval=com_low, maxval=com_high)
                 if self.com_shift > 0.0 else jnp.zeros(3))
    return {
        "delay": jax.random.randint(k[0], (), self.delay[0], self.delay[1] + 1),
        "slew": u(1, self.slew) if self.slew else jnp.asarray(jnp.inf),
        "backlash": u(2, self.backlash, (self.action_size,)),
        "mass_scale": u(3, self.mass) / self.total_mass if self.mass else jnp.ones(()),
        "kp": u(4, self.kp) if self.kp else jnp.asarray(self.model.actuator_gainprm[0, 0]),
        "friction": u(5, self.friction) if self.friction else jnp.asarray(self.model.geom_friction[self.floor_geom, 0]),
        "com_shift": com_delta,
    }
```

Lalu terapkan di `_model(dr)`:

```python
def _model(self, dr: dict[str, jax.Array]) -> mjx.Model:
    mx = self.mx
    if self.mass:
        mx = mx.replace(body_mass=mx.body_mass * dr["mass_scale"],
                        body_inertia=mx.body_inertia * dr["mass_scale"])
    if self.kp:
        mx = mx.replace(actuator_gainprm=mx.actuator_gainprm.at[:, 0].set(dr["kp"]),
                        actuator_biasprm=mx.actuator_biasprm.at[:, 1].set(-dr["kp"]))
    if self.friction:
        mx = mx.replace(geom_friction=mx.geom_friction.at[self.floor_geom, 0].set(dr["friction"]))
    if self.com_shift > 0.0:
        mx = mx.replace(body_ipos=mx.body_ipos.at[self.palm_body].add(dr["com_shift"]))
    return mx
```

**Kenapa ini krusial:**
- Mengubah `mass_scale` saja secara seragam tidak menggeser pusat massa relatif terhadap telapak, sedangkan di robot nyata bobot 3D-print + kabel + GY-521 + posisi tumpuan jari membuat sudut condong berdiri berbeda (`grav.x ≈ +0.35..+0.39` vs `+0.342` di XML).
- Dengan `com_shift = 0.012` m (`Δx ∈ [-7.2, +15.0] mm`), policy dipaksa menemukan gait yang **tetap seimbang** meskipun titik berat agak maju ke depan.

---

### 3.4 Fungsi Reward `HandEnv v3` di `step()`

Persamaan reward per langkah (`dt = 0.02 s`):

$$
r_t = \underbrace{2.0 \cdot \frac{\text{clip}(v_x, -\text{cap}, +\text{cap})}{v_{\text{cmd}}}}_{\text{forward progress}}
+ \underbrace{0.5 \cdot \mathbb{I}[\neg\text{fell}]}_{\text{alive}}
+ \underbrace{0.5 \cdot u_z}_{\text{upright}}
- \underbrace{w_{\text{rate}} \sum (\Delta a_i)^2}_{\text{smoothness}}
- \underbrace{w_{\text{torque}} \sum \text{load}_i^2}_{\text{servo load}}
- \underbrace{1.0 \cdot \mathbb{I}[\text{palm}]}_{\text{palm contact}}
$$
$$
+ \underbrace{w_{\text{clear}} \cdot \text{swing\_clear}}_{\text{0.0 pada v3 awal}}
- \underbrace{w_{\text{drag}} \cdot \text{drag}}_{\text{0.0 pada v3 awal}}
- \underbrace{w_{\text{posture}} \sum (q_i - q_{\text{home}, i})^2}_{\text{anti-bracing / anti-OK pose}}
- \underbrace{w_{\text{pitch}} \cdot \max(0,\, g_x - 0.45)^2}_{\text{BARU: anti-jatuh depan}}
$$

Keterangan suku baru `w_pitch`:
- `g_x = -data.site_xmat[self.imu_site][2, 0]` (komponen X vektor `gravity` di frame IMU, bernilai positif saat tangan menunduk ke depan).
- Di pose berdiri `HOME` normal, `g_x ≈ +0.34..+0.39` (`20°–23°`).
- Ambang batas **`PITCH_MARGIN = 0.45`** (`≈ 26.7°`) memberi ruang condong alami saat melangkah tanpa mengganggu jalan normal, tetapi mulai menghukum kuadratik begitu tangan mulai menukik ke depan menuju batas jatuh (`60°` / `up_z < 0.5`).

---

### 3.5 Ruang Aksi & Rantai Aktuator (`delay` → `slew` → `backlash`)

Rantai aktuator di `step()` tetap mempertahankan struktur `v2` yang sudah cocok dengan identifikasi mekanik (`mech_id.py`):
1. **Action clipping:** `action = clip(action, -1.0, 1.0)`
2. **Action delay (`1–3` step = `20–60 ms`):** `actions[dr["delay"]]`
3. **Skala target (`action_scale = 0.55 rad` = `±31.5°`):**
   - `0.25 rad` (`ppo_v2`) terlalu kecil → perintah awal `1.8°` mati total oleh backlash.
   - `0.90 rad` (`C2`, `D1`) terlalu besar → eksplorasi awal & bias `±40°` menjatuhkan tangan ke depan.
   - **`0.55 rad` (`±31.5°`)** berada di zona aman: cukup besar untuk menembus speling `5°–12°` dan gesekan meja, tetapi tidak cukup ekstrem untuk membalikkan tangan dalam 1 step.
4. **Slew rate (`0.15–0.23 rad/step` = `7.5–11.5 rad/s`):** `servo = state.servo + clip(target - state.servo, -slew, +slew)`
5. **Backlash deadband (`0.05–0.16 rad` = `3°–9°`):** `ctrl = clip(state.data.ctrl, servo - backlash/2, servo + backlash/2)`

> **Catatan lanjutan (opsional bila masih ada gap setelah linkage dikencangkan):**  
> Saat ini `s[self.s_jpos]` membaca sudut sendi **sesudah** backlash `ctrl`. Pada MG90S modifikasi nyata, potensiometer berada di poros servo (hanya terkena speling gearbox `2°–3°`, sedangkan speling `8°–15°` ada di ball-joint linkage setelah poros). Jika nanti masih terlihat selisih respon feedback, opsi `sensor_pre_backlash: bool = False` dapat ditambahkan di `_obs()` agar `jpos` observasi dibentuk dari `servo - home_ctrl` (atau campuran 80% `servo` + 20% `jpos`) sambil tetap menerapkan `backlash` ke `data.ctrl`.

---

### 3.6 Kontrak Ruang Observasi (`36-dim`, Identik dengan `deploy_rl.py`)

`HandEnv v3` **tidak mengubah urutan maupun satuan observasi**, sehingga firmware ESP32-S3 (`FIRMWARE_ML/src/*`) dan `build_obs()` di [deploy_rl.py](file:///home/hilal/robooooot/FPPP_ML/FIRMWARE_ML/scripts/deploy_rl.py#L320-L337) langsung kompatibel 100%:

| Indeks | Dim | Isi di `HandEnv._obs()` | Isi di `deploy_rl.py:build_obs()` | Catatan v3 |
| :---: | :---: | :--- | :--- | :--- |
| `0..2` | `3` | `-data.site_xmat[imu][2]` (`gravity`) | `state.gravity` (Mahony 200 Hz, `Rot_Z(180°)`) | `+ imu_noise (0.03)` saat training |
| `3..5` | `3` | `sensordata[s_gyro]` (`rad/s`) | `state.gyro_rads` | `+ imu_noise (0.03)` saat training |
| `6..8` | `3` | `sensordata[s_acc] / 9.81` (`g`) | `state.acc_g` (`g`) | Di v3 step 0 sudah `~1 g` berkat `settle_steps=10` |
| `9..16` | `8` | `sensordata[s_jpos] - home_ctrl` (`rad`) | `state.jpos_rad - HOME_CTRL` (`rad`) | `+ jpos_noise (0.04)` saat training |
| `17..24` | `8` | `sensordata[s_jvel] * 0.1` | `jvel_filtered * 0.1` (EMA `alpha=0.4`) | Sudah bersih dari sag 5 V di firmware (`sorted[3]` 200 Hz) |
| `25..32` | `8` | `last_action` (`[-1, 1]`) | `last_action` (`[-1, 1]`) | Sama |
| `33` | `1` | `command / 0.05` (`1.0`) | `command_speed / 0.05` (`1.0`) | Guard `safe_std` aktif di `deploy_rl.py` |
| `34..35` | `2` | `[sin(2π·f·t), cos(2π·f·t)]` | `[sin(2π·f·t), cos(2π·f·t)]` (`f = 2.0 Hz`) | **Wajib aktif pada v3** (`t` mulai 0 tepat sesudah 10 step hold) |

---

## 4. Integrasi ke `brax_env.py`, `ppo_v2.py`, `ars.py`, & `evaluate_sim2real.py`

1. **[src/brax_env.py](file:///home/hilal/robooooot/FPPP_ML/RL-AmazingHand/src/brax_env.py):**
   - Tambahkan ke `add_env_args(ap)`:
     - `--w-posture` (`type=float, default=0.0`)
     - `--settle-steps` (`type=int, default=0`)
     - `--friction` (`type=float, nargs=2, metavar=("LOW", "HIGH"), default=None`)
     - `--com-shift` (`type=float, default=0.0`)
     - `--w-pitch` (`type=float, default=0.0`)
   - Tambahkan pemetaan kelima key tersebut di `env_kwargs(settings)` (menggunakan `.get(..., default)` agar file `.json` lama tetap terbaca tanpa error).
2. **[src/ppo_v2.py](file:///home/hilal/robooooot/FPPP_ML/RL-AmazingHand/src/ppo_v2.py):**
   - Panggil `add_env_args(ap)` (hapus duplikasi `--action-scale` dan `--w-posture` lokal; set defaultnya via `ap.set_defaults(action_scale=0.25, w_posture=1.0)` jika ingin mempertahankan default `ppo_v2`).
   - Bangun environment lewat `kw = env_kwargs(vars(args))` dan `env = BraxHandEnv(**kw)`.
   - Saat menyimpan `f"{args.name}_best_params.pkl"`, simpan juga `f"{args.name}_best.json"` berisi `{"settings": settings, "best": ...}` agar `deploy_rl.py` dan `evaluate_sim2real.py` otomatis membaca `clock` dan `action_scale` yang benar untuk checkpoint `*_best`.
3. **[src/evaluate_sim2real.py](file:///home/hilal/robooooot/FPPP_ML/RL-AmazingHand/src/evaluate_sim2real.py):**
   - Tambahkan kondisi evaluasi ketiga **`"proxy_settled"`** (sama dengan `"proxy"` ditambah `settle_steps=10` dan `friction=(0.7, 0.7)`). Model v3 harus lulus `"proxy"` **dan** `"proxy_settled"` (`fell == 0%`, `distance >= 0.20 m`) sebelum di-deploy ke robot nyata.

---

## 5. Checklist Verifikasi Wajib Sebelum Mulai Training GPU

Jalankan pengecekan cepat ini di CPU/GPU sebelum memulai run panjang (`15M`–`35M` steps):

1. **Backward Compatibility:**
   - `HandEnv()` tanpa argumen baru harus menghasilkan dimensi observasi `34`, `total_mass = 0.4005 kg`, dan nilai `step 0` yang sama persis dengan commit `618480c`.
2. **Verifikasi `settle_steps=10`:**
   - Pada `env = HandEnv(clock_hz=2.0, settle_steps=10, mass=(0.343, 0.343), kp=(3.0, 3.0), friction=(0.7, 0.7), com_shift=0.012)`:
     - Cek `obs[6:9]` (`acc/g`) pada `reset()` → **`obs[8]` wajib berada di rentang `[0.85, 1.15]`** (bukan `~3.48`!).
     - Cek `obs[0:3]` (`gravity`) → `obs[2]` wajib `< -0.80` (tangan berdiri tegak, tidak jatuh saat settle).
3. **Verifikasi Stabilitas MJX Batch (`256`–`2048` envs):**
   - Rollout 100 step dengan `action = zeros(8)` → `fell == 0%`, tidak ada `NaN` pada `obs`, `reward`, atau `data.qpos`.
4. **Smoke Test Trainer (`--quick`):**
   - `python3 src/ars.py --quick --clock 2.0 --settle-steps 10 --w-posture 0.4 --w-pitch 0.5 --friction 0.5 1.05 --com-shift 0.012`
   - `python3 src/ppo_v2.py --quick --clock 2.0 --action-scale 0.55 --settle-steps 10 --w-posture 0.8 --w-pitch 0.5 --friction 0.5 1.05 --com-shift 0.012`
5. **Paritas Deploy Python:**
   - Jalankan `python3 FIRMWARE_ML/scripts/test_deploy_protocol.py` untuk memastikan loader `ArsPolicy`, `PpoPolicy`, dan `build_obs()` tetap 100% sinkron.
