# Rancangan dan panduan implementasi sistem pengujian Web GUI otomatis berbasis PPO dengan bantuan informasi semantik

## Ringkasan eksekutif

Dokumen ini merancang sebuah prototipe **sistem pengujian Web GUI otomatis** yang memosisikan aplikasi web sebagai **environment Gymnasium**, mengendalikan browser melalui **W3C WebDriver/Selenium**, melatih agen **Proximal Policy Optimization (PPO)** sebagai penjelajah utama, lalu menambahkan **semantic assistant** yang hanya diaktifkan saat eksplorasi mengalami stagnasi. Arsitektur ini dipilih karena PPO dirancang sebagai metode policy gradient yang sederhana diimplementasikan, mampu melakukan *multiple epochs of minibatch updates*, dan menjaga pembaruan kebijakan agar tidak bergerak terlalu jauh dari policy lama; di literatur pengujian Web GUI, pendekatan RL seperti **WebQT** dan **WebRLED** juga dilaporkan meningkatkan coverage dan temuan kegagalan dibanding baseline yang ada. Di sisi semantik, riset **HTML understanding** menunjukkan model bahasa dapat memahami elemen HTML dan meningkatkan kemampuan navigasi web dengan efisiensi data yang jauh lebih baik. citeturn14view0turn13view3turn18view3turn13view1turn19view2

Rekomendasi implementasi untuk prototipe 1–2 aplikasi web adalah **Python + FastAPI + Selenium 4 + Gymnasium + Stable-Baselines3**, dengan **SQLite mode WAL** sebagai penyimpanan default, **PostgreSQL JSONB** sebagai opsi jika eksperimen dijalankan paralel, dan **Structured Outputs** dari OpenAI untuk semantic assistant bila LLM API tersedia. Jika LLM API tidak tersedia, semantic assistant tetap dapat dijalankan dengan *rule engine* berbasis `label`, `aria-label`, `role`, `placeholder`, `name`, dan atribut `data-*`. WebDriver digunakan sebagai jalur eksekusi utama karena ia adalah antarmuka kendali browser dari proses terpisah; **WebDriver BiDi** dan **CDP/DOMSnapshot** diperlakukan sebagai pengaya opsional, bukan dependensi keras, karena BiDi masih berkembang dan Selenium sendiri menyatakan dukungan CDP bersifat sementara sampai BiDi lebih matang. citeturn23view3turn23view4turn20view2turn24view0turn24view1turn24view2turn17view1turn33view4

Untuk *smoke test* dan validasi awal *environment builder*, gunakan benchmark web seperti **MiniWoB++** atau **BrowserGym** sebelum menyentuh target nyata. MiniWoB++ memang mengikuti API Gymnasium dan memakai Selenium WebDriver, sedangkan BrowserGym memberi *gym environment* untuk otomatisasi web, tetapi BrowserGym sendiri masih aktif dikembangkan sehingga lebih aman diposisikan sebagai *benchmark harness* daripada fondasi runtime utama. citeturn15view6turn13view8turn30view0

## Tujuan dan ruang lingkup

Tujuan sistem adalah membangun **runner pengujian Web GUI berbasis agen** yang mampu: membuka target web, mengekstraksi DOM dan elemen interaktif, memetakan halaman menjadi state tetap berdimensi tetap, mengeksekusi aksi browser, melatih PPO untuk eksplorasi, mendeteksi stagnasi, meminta bantuan semantik secara terstruktur, menyimpan artefak eksekusi, dan mengevaluasi hasil terhadap baseline. Desain ini mengasumsikan browser dikendalikan dari proses luar melalui WebDriver dan *step loop* environment mengikuti pola `reset() -> step(action) -> observation, reward, terminated, truncated, info` seperti di Gymnasium. citeturn23view3turn30view0

Beberapa detail implementasi memang **tidak ditentukan** oleh permintaan awal. Agar AI agent bisa langsung bergerak tanpa menunggu klarifikasi tambahan, keputusan default yang aman untuk prototipe ditetapkan seperti pada tabel berikut.

| Parameter | Status | Default prototipe | Opsi lain |
|---|---|---:|---|
| Target web spesifik | Tidak ditentukan | 1 aplikasi staging/demo + 1 benchmark smoke | 2 aplikasi staging internal; 1 aplikasi e-commerce + 1 aplikasi form-heavy |
| Browser utama | Tidak ditentukan | Chrome/Chromium headless | Firefox untuk validasi lintas browser |
| Mode autentikasi | Tidak ditentukan | `none` atau *pre-auth cookie/session bootstrap* | Login skrip deterministik sebelum episode dimulai |
| LLM provider untuk semantic assistant | Tidak ditentukan | OpenAI Responses API + Structured Outputs | *Rule engine* deterministik; model lokal |
| Basis data | Tidak ditentukan | SQLite WAL | PostgreSQL JSONB bila multi-run paralel |
| Deployment | Tidak ditentukan | Lokal via Docker Compose | CI GitHub Actions + Selenium Grid |
| Skala eksperimen | Tidak ditentukan | 1 mesin, 1–4 browser paralel | Grid hub/node bila butuh kapasitas lebih tinggi |

Batas ruang lingkup untuk **v1**: hanya Web GUI, hanya aksi browser aman (klik, input teks sintetik, scroll, submit, back, refresh), hanya pengujian yang memiliki otorisasi, dan hanya target 1–2 aplikasi. Yang **di luar cakupan v1**: CAPTCHA, OTP/SMS, login sosial, *file upload* kompleks, input pembayaran asli, eksploitasi keamanan, dan pengujian produksi tanpa izin. Browser automation tetap dilaksanakan lewat WebDriver biasa, sedangkan fitur BiDi seperti *event streaming* dan *network handlers* digunakan hanya untuk pengayaan deteksi kegagalan bila browser mendukung. citeturn23view4turn20view0turn20view2

Sumber semantik utama sistem adalah **accessible name**, relasi `<label for=id>`, *implicit label nesting*, atribut ARIA, dan teks terlihat. W3C menjelaskan bahwa *accessible name* adalah nama/deskripsi yang diekspos ke *accessibility APIs*; MDN menegaskan bahwa nama ini dapat berasal dari teks konten, `aria-label`, `aria-labelledby`, atau label terkait, dan untuk input, pasangan `<label>`–`<input>` membuat deskripsi kontrol lebih presisi. Karena itu, semantic assistant harus mendahulukan **semantik native HTML** dan baru menggunakan ARIA sebagai pelengkap. citeturn13view7turn34view1turn34view2turn34view3turn34view4

## Kebutuhan, metrik, dan API

Kontrak data sistem sebaiknya didefinisikan sebagai **Pydantic models** dan diekspos sebagai **JSON Schema**. Pydantic mendukung `BaseModel.model_json_schema()`, sementara OpenAI Structured Outputs mendukung keluaran yang dibatasi oleh schema dan juga menyediakan pola `responses.parse(..., text_format=MyModel)` untuk parsing langsung ke objek bertipe. Itu membuat semantic assistant jauh lebih mudah diuji dan meminimalkan *post-processing* JSON rapuh. citeturn26view0turn17view1turn33view4

| ID | Jenis | Kebutuhan | Input inti | Output inti | Prioritas | Kriteria terima |
|---|---|---|---|---|---|---|
| FR-01 | Fungsional | Mendaftarkan target/aut under test | Konfigurasi target JSON/YAML | `target_id` | Tinggi | Target tersimpan dan tervalidasi |
| FR-02 | Fungsional | Membuka sesi browser baru | `target_id`, browser, headless, seed | `session_id` | Tinggi | Browser terbuka dan halaman awal termuat |
| FR-03 | Fungsional | Mengekstraksi elemen interaktif dan metadata semantik | DOM aktif | daftar `actionable_elements` | Tinggi | Terdapat elemen dengan UID stabil |
| FR-04 | Fungsional | Membentuk observation tetap untuk RL | snapshot halaman + histori | tensor/global vec + top-K elems | Tinggi | PPO dapat menerima observation tanpa error |
| FR-05 | Fungsional | Memetakan action index ke aksi UI aktual | action id + action map | aksi browser | Tinggi | Klik/input/scroll berjalan sesuai mapping |
| FR-06 | Fungsional | Menjalankan agen PPO untuk memilih aksi | observation | `action_id`, logprob, value | Tinggi | Aksi terpilih tiap step |
| FR-07 | Fungsional | Mendeteksi stagnasi eksplorasi | jendela histori | `is_stagnant`, reason | Tinggi | Event stagnasi tercatat saat kondisi terpenuhi |
| FR-08 | Fungsional | Meminta rencana dari semantic assistant | ringkasan halaman + kandidat + alasan stagnasi | ranked suggestions + template input | Tinggi | JSON valid sesuai schema |
| FR-09 | Fungsional | Menyimpan artefak eksekusi | step event | screenshot, DOM, JSONL, DB row | Tinggi | Artefak bisa ditelusuri per run/episode/step |
| FR-10 | Fungsional | Menyimpan dan memuat checkpoint model | object model + metadata | arsip checkpoint | Tinggi | Model dapat di-*resume* |
| FR-11 | Fungsional | Mengevaluasi hasil lintas baseline | kumpulan run | tabel metrik + laporan | Tinggi | Tersedia ringkasan per target/varian |
| FR-12 | Fungsional | Mengekspos kontrol via API/CLI | HTTP/CLI args | status run dan event stream | Sedang | Run dapat dimulai, dihentikan, dipantau |
| NFR-01 | Nonfungsional | Reproducibility | seed tetap | hasil yang dapat diulang | Tinggi | Konfigurasi run tersimpan lengkap |
| NFR-02 | Nonfungsional | Robustness DOM dinamis | SPA/DOM mutasi | retry/re-locate | Tinggi | Stale/intercepted action turun |
| NFR-03 | Nonfungsional | Observability | event internal | traces, metrics, logs | Tinggi | Run dapat di-debug secara pasca-mortem |
| NFR-04 | Nonfungsional | Privacy/security | data sensitif pada DOM | redaksi/masking | Tinggi | Nilai sensitif tidak masuk log mentah |
| NFR-05 | Nonfungsional | Portabilitas | local/CI/container | deployment konsisten | Sedang | Menjalankan runner via Docker Compose |
| NFR-06 | Nonfungsional | Cost control semantic calls | LLM/API budget | cooldown, cache, fallback | Sedang | Semantic assistant tidak dipanggil berlebihan |

Ambang berikut adalah **target penerimaan prototipe**, bukan klaim empiris. Angka ini dipakai AI agent sebagai *quality gate* saat implementasi dan eksperimen.

| Kategori | Metrik | Definisi operasional | Target prototipe | Kondisi alarm |
|---|---|---|---:|---:|
| Runtime | Browser bootstrap p95 | waktu dari `create session` hingga halaman awal siap | ≤ 15 s | > 20 s |
| Runtime | DOM extraction p95 | satu kali ekstraksi state | ≤ 1.0 s | > 2.0 s |
| Runtime | LLM semantic latency p95 | satu panggilan semantic assistant | ≤ 5 s | > 8 s |
| Kualitas aksi | Action success rate | aksi valid / total aksi | ≥ 85% | < 75% |
| Kualitas aksi | Retry-resolved rate | error aksi yang terselesaikan oleh retry | ≥ 60% | < 40% |
| Kualitas semantik | Structured parse success | response semantic valid schema / total call | ≥ 99% | < 95% |
| Eksplorasi | Relative coverage uplift | `(RC_proposed - RC_baseline) / RC_baseline` | ≥ 10% | < 0% |
| Eksplorasi | Escape success rate | semantic escape berhasil / semantic invocation | ≥ 40% | < 25% |
| Deteksi failure | Unique app failures uplift | kenaikan temuan unik vs PPO | ≥ 5% | < 0% |
| Stabilitas | Crash-free runs | run selesai tanpa browser/api crash | ≥ 90% | < 80% |
| Determinisme | Std/mean coverage antar-seed | koefisien variasi coverage | ≤ 0.15 | > 0.25 |

Because semantic assistant akan memanggil model eksternal, *backoff* dan *cooldown* wajib diimplementasikan. OpenAI mendokumentasikan bahwa *rate limit* diukur pada RPM, RPD, TPM, TPD, dan IPM, sehingga cache, *retry with exponential backoff*, dan pembatasan panggilan saat stagnasi adalah desain minimum, bukan optimasi opsional. citeturn17view3

Basis API internal yang direkomendasikan ialah `/api/v1`. Endpoint utamanya adalah sebagai berikut.

| Method | Endpoint | Tujuan | Request inti | Response inti |
|---|---|---|---|---|
| POST | `/api/v1/targets` | daftar target baru | `TargetCreate` | `Target` |
| GET | `/api/v1/targets` | daftar seluruh target | query opsional | array `Target` |
| POST | `/api/v1/runs` | memulai eksperimen/run | `RunCreate` | `Run` |
| GET | `/api/v1/runs/{run_id}` | detail status run | path id | `RunDetail` |
| GET | `/api/v1/runs/{run_id}/events` | stream/log event | cursor, limit | array `RunEvent` |
| POST | `/api/v1/runs/{run_id}/control` | pause/resume/stop | `{action}` | `RunControlResult` |
| POST | `/api/v1/runs/{run_id}/step` | *manual debugger step* | `ActionOverride` | `StepResult` |
| POST | `/api/v1/semantics/plan` | debug semantic assistant | `SemanticPlanRequest` | `SemanticPlanResponse` |
| GET | `/api/v1/checkpoints/{run_id}` | daftar checkpoint | path id | array `CheckpointMeta` |
| POST | `/api/v1/evaluations/compare` | komparasi baseline vs usulan | `EvaluationRequest` | `EvaluationReport` |
| GET | `/healthz` | healthcheck service | — | `{status:"ok"}` |
| GET | `/metrics` | Prometheus scrape endpoint | — | text metrics |

**Contoh request inti** untuk memulai run:

```json
{
  "target_id": "juice-shop-staging",
  "variant": "ppo_semantic",
  "seed": 42,
  "browser": "chrome",
  "headless": true,
  "budget": {
    "max_steps": 1500,
    "max_minutes": 30
  },
  "ppo_config": {
    "algo": "ppo",
    "use_action_mask": true,
    "learning_rate": 0.0003,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2
  },
  "semantic_config": {
    "enabled": true,
    "provider": "openai",
    "mode": "on_stagnation_only",
    "cooldown_steps": 8,
    "timeout_ms": 5000
  }
}
```

**Contoh response ringkas**:

```json
{
  "run_id": "run_2026_04_27_0001",
  "status": "running",
  "target_id": "juice-shop-staging",
  "variant": "ppo_semantic",
  "seed": 42,
  "started_at": "2026-04-27T09:00:00+08:00",
  "artifacts_dir": "artifacts/run_2026_04_27_0001"
}
```

## Arsitektur dan desain modul

Lapisan eksekusi harus memusatkan seluruh aksi browser pada kombinasi **WebDriver + Selenium**. W3C WebDriver mendefinisikan wire protocol netral bahasa/platform untuk mengontrol browser dari proses terpisah dan memanipulasi elemen DOM. Di atasnya, Selenium menyediakan *locator strategies*, interaksi elemen yang meniru perilaku pengguna, pengecekan *interactable*, serta mekanisme *explicit wait*. Selenium juga secara eksplisit memperingatkan agar **tidak mencampur implicit dan explicit waits**, karena timeout menjadi tak terduga. Maka implementasi v1 harus menetapkan **implicit wait = 0** dan seluruh sinkronisasi dilakukan dengan **explicit wait** + kondisi yang jelas. citeturn23view3turn23view0turn23view1turn16view1turn16view0

Untuk ekstraksi semantik dan observasi, jalur yang paling stabil adalah `execute_script` pada halaman aktif untuk mengambil atribut dan teks kandidat elemen. Untuk browser Chromium, dua pengaya opsional sangat berguna: **DOMSnapshot.captureSnapshot**, yang dapat mengembalikan *full DOM tree* beserta layout/style dan *flattened shadow DOM/iframes*; dan **WebDriver BiDi**, yang menambahkan *event streaming* dua arah dan namespace seperti `network`/`script`. Karena BiDi dan spesifikasi WebDriver saat ini masih berupa *working draft*, desain prototipe harus menjadikan keduanya sebagai *progressive enhancement*, bukan pondasi wajib. citeturn21view0turn23view4turn20view0turn20view1turn15view0

```mermaid
flowchart LR
    subgraph AUT["Application Under Test"]
        B["Browser Session<br/>Chrome/Firefox"]
    end

    subgraph CORE["Core Testing Engine"]
        RC["Run Controller / API"]
        WM["WebDriver Manager"]
        DE["DOM Extractor"]
        EB["Environment Builder"]
        AG["PPO Agent"]
        AE["Action Executor"]
        SD["Stagnation Detector"]
        EV["Evaluator"]
        LG["Logger / Telemetry"]
    end

    subgraph SEM["Semantic Layer"]
        SN["DOM Sanitizer"]
        SA["Semantic Assistant<br/>LLM / Rule Engine"]
        SM["Semantic Memory Cache"]
    end

    subgraph ST["Storage & Artifacts"]
        DB[("SQLite WAL / PostgreSQL")]
        AR[("Screenshots / DOM / JSONL / Checkpoints")]
        MT[("Prometheus / OTEL")]
    end

    RC --> WM --> B
    B --> DE --> EB --> AG
    AG --> AE --> B
    EB --> SD
    SD -->|stagnation| SN --> SA --> SM --> AE
    DE --> LG
    AE --> LG
    SD --> LG
    SA --> LG
    LG --> DB
    LG --> AR
    LG --> MT
    DB --> EV
    AR --> EV
    EV --> RC
```

```mermaid
sequenceDiagram
    participant Runner
    participant Browser
    participant Extractor
    participant Env
    participant PPO
    participant Detector
    participant Semantic
    participant Store

    Runner->>Browser: create session + open target
    Runner->>Extractor: extract DOM/actionable elements
    Extractor->>Env: normalized observation
    Env->>PPO: obs_t
    PPO->>Runner: action_id
    Runner->>Browser: execute action
    Browser-->>Runner: result/artifacts
    Runner->>Detector: update(history, reward, fingerprints)
    alt stagnation detected
        Detector->>Semantic: plan(page summary, candidates, reason)
        Semantic-->>Runner: ranked suggestions + input templates
        Runner->>Browser: execute recovery action
    end
    Runner->>Store: persist step event
    Runner->>Extractor: next extraction
```

| Modul | Tanggung jawab | Input utama | Output utama | Catatan |
|---|---|---|---|---|
| Run Controller / API | orkestrasi run, episode, seed, budget | request API/CLI | status run, event stream | FastAPI + Typer |
| WebDriver Manager | lifecycle browser/session | target config, browser config | `driver`, `session_id` | local driver atau remote grid |
| DOM Extractor | ekstraksi kandidat elemen + semantik | `driver` aktif | `PageSnapshot` | JS extractor utama; CDP/BiDi opsional |
| Environment Builder | state tensor, action map, reward hooks | `PageSnapshot`, history | `Observation`, `ActionMap` | implementasi `gym.Env` |
| PPO Agent | policy/value learning | observation, rollout | action, value, updated policy | SB3 PPO; opsional MaskablePPO |
| Action Executor | action -> browser command | action map item | result + latency + artifacts | retry/re-locate/wait |
| Stagnation Detector | deteksi eksplorasi buntu | state fingerprint window | boolean + reason | berbasis coverage delta dan repetisi |
| Semantic Assistant | rencana aksi semantik saat stagnan | sanitized page summary | ranked actions + template input | OpenAI atau rule-based |
| Logger / Telemetry | JSONL, DB sink, metrics/traces | semua event | log/counter/histogram | correlation id/trace id wajib |
| Evaluator | agregasi run, perbandingan baseline | DB + artifacts | summary/report | CSV/JSON/Markdown |

**Representasi state.** Observation wajib **tetap berdimensi tetap** agar PPO stabil. Gunakan dua komponen: `(a)` **global page vector**, `(b)` **top-K actionable elements**. *Global page vector* minimal berisi: hash path URL, hash title, fingerprint DOM, jumlah tombol/input/link/form/modal, posisi scroll, fase episode, dan ringkasan histori coverage. Untuk **top-K actionable elements** (misalnya K=64), setiap elemen membawa fitur: `uid`, `tag`, `type`, `role`, `accessible_name`, teks pendek, `name/id/data-*`, `placeholder`, `href`, `visible`, `enabled`, `checked`, `required`, koordinat `(x,y,w,h)` ternormalisasi, kedalaman DOM, dan bendera `clickable`. Bila memakai Chromium enrichers, tambahkan `eventListeners`, `isClickable`, dan `boundingBox` dari DOMSnapshot. Accessible name dan relasi label harus diprioritaskan karena pada elemen input/form, pasangan label-lah yang paling kuat menyatakan tujuan kontrol. citeturn34view1turn34view2turn34view3turn21view0

**Representasi action.** Untuk menjaga PPO tetap sederhana, gunakan **daftar kandidat aksi berdimensi tetap** yang dibangun ulang di setiap step. Contoh peta aksi: `K_click` slot для klik elemen kandidat, `K_type` slot untuk input teks ke elemen kandidat bertipe input/textarea, ditambah aksi global seperti `SCROLL_DOWN`, `SCROLL_UP`, `BACK`, `REFRESH`, `CLOSE_MODAL`, `SUBMIT_PRIMARY`. Implementasi paling aman untuk prototipe adalah **PPO dengan invalid action masking**; SB3 Contrib memang menyediakan **Maskable PPO**. Jika tim ingin kepatuhan ketat pada PPO inti saja, slot invalid harus dipetakan ke *no-op* berpenalti. citeturn29view0

**Fungsi reward.** Reward harus mendorong eksplorasi dan memisahkan “kemajuan eksplorasi” dari “noise otomasi”. Konfigurasi awal yang disarankan:

```text
r = +1.0  jika state fingerprint baru
  +0.3    jika elemen unik baru berhasil diinteraksi
  +0.5    jika terjadi transisi form/dialog bermakna
  +2.0    jika terdeteksi unique app failure
  -0.2    jika aksi gagal/no-op
  -0.4    jika halaman/fingerprint berulang
  -0.1    biaya langkah konstan kecil
```

**PPO inti.** Gunakan objektif klip klasik:
\[
L^{\text{CLIP}}(\theta)=\mathbb{E}_t\left[\min\left(r_t(\theta)\hat A_t,\ \text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\right)\right]
\]
dengan
\[
r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}.
\]
Untuk *starter config*, parameter default SB3 PPO sudah cukup masuk akal untuk baseline: `learning_rate=3e-4`, `n_steps=2048`, `batch_size=64`, `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`. Angka tersebut harus diperlakukan sebagai **starting point**, bukan konfigurasi final. citeturn14view0turn32view0turn32view1turn32view2turn32view3turn32view4

**Stagnation detector.** Gunakan detektor berbasis jendela `W` step dengan sinyal berikut: tidak ada state baru selama `K1` step, tidak ada elemen unik baru selama `K2` step, rasio fingerprint berulang `> tau_repeat`, rasio aksi gagal `> tau_fail`, atau halaman yang sama muncul terlalu sering. Default aman: `W=20`, `K1=12`, `K2=20`, `tau_repeat=0.70`, `tau_fail=0.40`. Output modul: `{is_stagnant, reason_codes[], confidence, suggested_mode}`.

**Semantic assistant.** Modul ini **bukan pengendali utama**, tetapi *recovery planner*. Ia dipanggil hanya ketika stagnasi terdeteksi dan *cooldown* telah habis. Input yang dikirim ke LLM harus disanitasi: max `top_n=25` kandidat, teks dipotong, nilai input sensitif dimask, hanya atribut whitelisted dikirim. Output minimal:

```json
{
  "page_intent": "login|search|checkout|settings|unknown",
  "recommended_actions": [
    {
      "element_uid": "el_17",
      "action_type": "click",
      "confidence": 0.92,
      "reason": "Primary CTA with accessible name 'Login'"
    }
  ],
  "input_templates": [
    {
      "element_uid": "el_08",
      "semantic_type": "email",
      "value": "tester@example.com"
    }
  ],
  "should_override_ppo": true
}
```

Semantic fallback tanpa LLM harus memakai aturan sederhana namun kuat: *regex* di `accessible_name`, `label`, `placeholder`, `name`, `type`, `role`, dan teks tombol. Bila aplikasi menyediakan atribut `data-*` yang stabil, atribut itu dinaikkan prioritasnya sebagai *selector hint* karena data attributes memang lazim dipakai untuk menyimpan keadaan/data DOM yang relevan bagi perilaku aplikasi. citeturn34view0turn34view1

## Data, implementasi, deployment, dan operasi AI agent

Untuk prototipe, **SQLite + WAL** adalah pilihan default yang paling murah secara operasional. SQLite memiliki JSON functions/operators sehingga metadata eksperimen dapat tetap disimpan sebagai JSON, dan WAL memberi pola *append* yang cocok untuk log eksperimen kecil-menengah. Bila AI agent akan menjalankan banyak runner paralel atau analisis query berat, pindah ke **PostgreSQL `jsonb`** lebih aman karena `jsonb` disimpan dalam format biner yang lebih efisien diproses dan mendukung indexing. Checkpoint model mengikuti format arsip `.zip` ala Stable-Baselines3 yang memuat parameter jaringan dan parameter algoritmik. citeturn24view0turn24view1turn24view2turn24view3

Logging sebaiknya dibagi dua: **JSONL/DB event log** untuk audit detail per-step dan **metrics/traces** untuk observability runtime. Python `logging` cocok sebagai fondasi karena seluruh modul dapat berpartisipasi di hierarki log yang sama; logging dari banyak thread didukung dengan baik, tetapi menulis ke **satu file yang sama dari banyak proses** tidak direkomendasikan. Karena itu, AI agent harus menulis **satu JSONL per run/per process**, lalu mengagregasikannya setelah eksperimen selesai. Untuk telemetry, gunakan **OpenTelemetry** hanya untuk traces+metrics, dan bukan logs utama, karena dokumentasi OpenTelemetry Python saat ini menunjukkan traces dan metrics stabil sedangkan logs masih dalam status development. Tipe metrik Prometheus: pakai **Counter** untuk total event, **Gauge** untuk snapshot state, dan **Histogram** untuk latency/distribusi. citeturn31view0turn31view1turn15view12turn17view6

**Struktur repositori yang direkomendasikan:**

```text
repo/
  configs/
    targets/
    experiments/
  src/
    api/
    cli/
    core/
      webdriver_manager.py
      action_executor.py
      retry_policy.py
    env/
      gui_env.py
      state_encoder.py
      reward_model.py
      action_mapper.py
    extractors/
      dom_extractor.py
      cdp_enricher.py
    agents/
      ppo_trainer.py
      policy_wrappers.py
    semantics/
      planner.py
      rule_engine.py
      schemas.py
      cache.py
    telemetry/
      logging_setup.py
      metrics.py
      tracing.py
    storage/
      models.py
      repositories.py
      checkpoint_store.py
    evaluation/
      dedup.py
      compare.py
      report.py
  tests/
    unit/
    integration/
    e2e/
    fixtures/
  artifacts/
  docker/
  scripts/
```

**Skema data minimum** yang perlu dibuat:

```sql
CREATE TABLE targets (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  base_url TEXT NOT NULL,
  config_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE runs (
  id TEXT PRIMARY KEY,
  target_id TEXT NOT NULL,
  variant TEXT NOT NULL,
  seed INTEGER NOT NULL,
  status TEXT NOT NULL,
  config_json TEXT NOT NULL,
  started_at TEXT NOT NULL,
  ended_at TEXT,
  FOREIGN KEY(target_id) REFERENCES targets(id)
);

CREATE TABLE states (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  episode_no INTEGER NOT NULL,
  step_no INTEGER NOT NULL,
  url TEXT,
  title TEXT,
  fingerprint TEXT NOT NULL,
  features_json TEXT NOT NULL,
  screenshot_path TEXT,
  dom_path TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE actions (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  episode_no INTEGER NOT NULL,
  step_no INTEGER NOT NULL,
  action_type TEXT NOT NULL,
  element_uid TEXT,
  params_json TEXT,
  source TEXT NOT NULL,   -- ppo | semantic | fallback | manual
  success INTEGER NOT NULL,
  latency_ms INTEGER,
  reward REAL NOT NULL,
  error_type TEXT,
  error_message TEXT
);

CREATE TABLE stagnation_events (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  episode_no INTEGER NOT NULL,
  step_no INTEGER NOT NULL,
  repeated_ratio REAL NOT NULL,
  failed_action_ratio REAL NOT NULL,
  reason_json TEXT NOT NULL,
  confidence REAL NOT NULL
);

CREATE TABLE semantic_calls (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  episode_no INTEGER NOT NULL,
  step_no INTEGER NOT NULL,
  provider TEXT NOT NULL,
  model_name TEXT,
  request_json TEXT NOT NULL,
  response_json TEXT,
  parsed_ok INTEGER NOT NULL,
  latency_ms INTEGER,
  token_usage_json TEXT
);

CREATE TABLE failures (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  episode_no INTEGER NOT NULL,
  step_no INTEGER NOT NULL,
  failure_class TEXT NOT NULL,   -- APP_JS_ERROR | APP_HTTP_5XX | BLANK_PAGE | ...
  fingerprint TEXT NOT NULL,
  message TEXT,
  stack_top TEXT,
  screenshot_path TEXT,
  dom_path TEXT,
  dedup_group TEXT NOT NULL
);

CREATE TABLE checkpoints (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  step_no INTEGER NOT NULL,
  path TEXT NOT NULL,
  meta_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);
```

**Contoh event JSONL per-step:**

```json
{
  "ts": "2026-04-27T09:11:13.218+08:00",
  "run_id": "run_2026_04_27_0001",
  "episode_no": 3,
  "step_no": 41,
  "trace_id": "3f9f8d...",
  "url": "https://staging.example.com/login",
  "fingerprint": "6f58...",
  "action": {
    "source": "ppo",
    "action_type": "click",
    "element_uid": "el_17"
  },
  "reward": 1.3,
  "coverage_delta": {
    "new_state": true,
    "new_element": true
  },
  "latency_ms": {
    "extract": 281,
    "act": 143,
    "total": 512
  },
  "errors": []
}
```

**Langkah implementasi yang direkomendasikan untuk AI agent** adalah urutan berikut.

1. **Bootstrap repo dan kontrak data**: buat `Pydantic models`, config loader, DB migration awal, CLI dasar, endpoint healthcheck.  
2. **Implement WebDriver Manager**: local driver dulu; satu command path untuk local dan remote grid.  
3. **Implement DOM Extractor utama**: `execute_script` untuk kumpulan elemen interaktif; tambahkan accessible name, relasi label, role, atribut penting, box model, visibility.  
4. **Implement GUI Environment**: `reset`, `step`, `observation_space`, `action_map`, `reward_model`, `fingerprint`.  
5. **Bangun baseline random/heuristic**: ini penting untuk *smoke test* action execution sebelum PPO dilatih.  
6. **Integrasi PPO**: mulai dari policy MLP sederhana atas flattened observation.  
7. **Tambahkan stagnation detector**: murni aturan/statistik terlebih dahulu.  
8. **Tambahkan semantic assistant**: mulai dari rule engine; lalu sambungkan OpenAI Structured Outputs sebagai mode opsional.  
9. **Tambah artefak dan evaluator**: screenshot, DOM dump, failure dedup, report comparison.  
10. **Bungkus dalam deployment lokal + CI**: Docker Compose, healthchecks, unit/integration/e2e, eksperimen multi-seed.  

**Pseudocode loop utama**:

```python
obs, info = env.reset(seed=seed)
while not budget_exhausted():
    action_id, policy_meta = agent.predict(obs)
    step_result = env.step(action_id)

    logger.log_step(obs=obs, action=action_id, step_result=step_result, meta=policy_meta)

    detector_state = stagnation_detector.update(
        fingerprint=step_result.info["fingerprint"],
        reward=step_result.reward,
        action_success=step_result.info["action_success"],
        new_state=step_result.info["new_state"],
        new_element=step_result.info["new_element"],
    )

    if detector_state.is_stagnant and semantic_cooldown.ready():
        plan = semantic_assistant.plan(
            page_summary=env.current_page_summary(),
            candidates=env.current_candidates(top_n=25),
            stagnation_reason=detector_state.reason_codes,
        )
        logger.log_semantic(plan)

        if plan.should_override_ppo:
            recovery_action = env.map_semantic_plan_to_action(plan)
            step_result = env.step(recovery_action)
            logger.log_semantic_recovery(step_result)

    agent.observe(step_result)
    obs = step_result.observation

    if step_result.terminated or step_result.truncated:
        obs, info = env.reset()
```

**Pseudocode retry policy**:

```python
def safe_execute(action):
    for attempt in range(3):
        try:
            return executor.execute(action)
        except StaleElementError:
            executor.relocate(action.element_uid)
            wait.until_element_present(action.element_uid)
        except ClickInterceptedError:
            wait.until_clickable(action.element_uid)
            executor.scroll_into_view(action.element_uid)
        except RateLimitError:
            sleep(backoff(attempt))
        except InvalidSemanticJSON:
            if attempt == 0:
                return semantic_assistant.retry_with_compact_prompt()
            break
    return fallback_noop_or_rule_action(action)
```

Retry policy di atas sengaja memetakan error yang memang dijelaskan Selenium: *stale element*, *click intercepted*, elemen yang tidak interactable, dan kebutuhan explicit waits/scrolling saat animasi atau overlap terjadi. Untuk semantic assistant, *backoff* mengikuti prinsip rate-limit handling dari OpenAI. citeturn6search2turn16view2turn16view3turn17view3

**Semantic assistant berbasis OpenAI** sebaiknya memakai `responses.parse` atau `responses.create` dengan schema terstruktur. Jika AI agent hanya butuh JSON hasil rencana aksi, gunakan structured `text.format`/schema; jika di masa depan assistant perlu meminta konteks tambahan atau memanggil utilitas internal, ekspor utilitas itu sebagai *function tools*. OpenAI juga menekankan bahwa schema yang baik perlu key yang jelas, deskripsi yang jelas, dan dievaluasi terus lewat eval. citeturn33view4turn22view0turn22view1turn33view2turn22view2

**Template prompt** yang dapat langsung dipakai AI agent:

```text
TEMPLATE IMPLEMENTASI MODUL
Anda adalah AI software engineer.
Implementasikan modul: {module_name}
Kontrak input: {input_contract}
Kontrak output: {output_contract}
Batasan:
- Jangan ubah kontrak publik tanpa memperbarui schemas.py
- Tulis unit test pytest untuk kasus normal, edge case, dan error path
- Gunakan logging terstruktur dengan field: run_id, episode_no, step_no, trace_id
- Jika modul menyentuh browser, gunakan explicit wait; implicit wait harus 0
Hasil yang diminta:
1) file implementasi
2) file test
3) catatan trade-off singkat
```

```text
TEMPLATE PENULISAN TEST
Tulis test untuk {module_name}.
Fokus:
- valid input
- invalid input
- timeout/retry
- snapshot/regression bila relevan
- determinisme dengan seed
Output:
- daftar test case
- fixture yang dibutuhkan
- kode pytest lengkap
```

```text
TEMPLATE TRIAGE KESALAHAN RUN
Analisis artefak berikut:
- summary.json
- latest 50 events.jsonl
- screenshot terakhir
- dom dump terakhir
Tentukan:
1) apakah ini bug aplikasi atau noise otomasi
2) akar masalah paling mungkin
3) patch minimal yang aman
4) test regresi yang harus ditambah
Jawab dalam JSON schema:
{classification, root_cause, patch_plan, regression_tests}
```

```text
TEMPLATE EKSPERIMEN
Jalankan eksperimen untuk target {target_id} dengan varian:
- random
- ppo
- ppo_semantic
Gunakan {n_seeds} seed, budget {budget_minutes} menit per seed.
Hasilkan:
- tabel metrik agregat
- deltas vs baseline
- daftar failure fingerprint unik
- rekomendasi hyperparameter berikutnya
```

**Checklist eksekusi otomatis untuk AI agent**:

- [ ] Buat kontrak data `schemas.py` dan fixture config target.
- [ ] Implement `webdriver_manager.py` dan *smoke test* buka halaman.
- [ ] Implement `dom_extractor.py` dan validasi minimal 20 atribut per elemen.
- [ ] Implement `gui_env.py` dengan `reset/step`.
- [ ] Implement baseline random dan jalankan 1 episode smoke test.
- [ ] Integrasikan PPO dan checkpointing.
- [ ] Implement stagnation detector.
- [ ] Implement semantic rule engine.
- [ ] Integrasikan semantic LLM mode dengan parse schema.
- [ ] Tambahkan DB sink + JSONL + screenshot + DOM dump.
- [ ] Tambahkan evaluator dan report generator.
- [ ] Jalankan unit, integration, e2e, lalu eksperimen multi-seed.

**Deployment lokal** yang direkomendasikan adalah: `app/api`, `runner`, `selenium`, `db`, dan `metrics`. Untuk Selenium, mode **Grid Standalone** adalah jalur tercepat karena memberi Grid fungsional penuh dengan satu command dan umum dipakai untuk debug lokal, quick suites, serta CI. Untuk Docker Compose, gunakan `depends_on` + `healthcheck`, karena Compose hanya menjamin service “running”, bukan “ready”. Untuk CI, gunakan **GitHub Actions matrix** agar unit/integration dapat diuji pada beberapa kombinasi Python/broswer profile bila diperlukan. citeturn27view1turn24view5turn24view6turn25view0

**Mock CLI** yang direkomendasikan untuk operator:

```text
$ python -m src.cli run configs/targets/target_a.yaml --variant ppo_semantic --seed 42
[09:00:02] run_id=run_2026_04_27_0001 target=target_a browser=chrome headless=true
[09:00:05] session created url=/ actionable_elements=38
[09:00:19] episode=1 step=14 action=click(el_17) reward=+1.30 new_state=1 new_element=1
[09:00:43] episode=1 step=29 action=click(el_05) reward=-0.20 repeat_state=1
[09:00:44] stagnation detected window=20 repeated_ratio=0.75 fail_ratio=0.15
[09:00:45] semantic plan: page_intent=login should_override_ppo=true
[09:00:45] recovery action=type(el_08,tester@example.com)
[09:00:47] recovery action=click(el_17)
[09:01:04] APP_JS_ERROR detected fingerprint=app_js_45e9...
[09:30:00] completed unique_states=182 relative_coverage=0.84 failures=4 semantic_calls=7 escapes=5
```

## Pengujian, evaluasi, jadwal, dan risiko

Untuk bagian ini, gunakan pendekatan **eval-driven development**. OpenAI secara eksplisit menyarankan: evaluasi sedini mungkin, buat eval yang spesifik terhadap tugas, log semuanya, otomatisasi scoring jika memungkinkan, dan jalankan evaluasi terus-menerus. Itu sangat cocok dengan sistem ini: black-box test untuk fungsi dasar, *offline semantic eval* untuk prompt/schema, dan eksperimen multi-seed untuk metrik coverage/failure. citeturn22view2turn22view3

**Rencana pengujian black-box fungsional**:

| No | Skenario | Input | Hasil diharapkan | Status template |
|---|---|---|---|---|
| 1 | Registrasi target | `TargetCreate` valid | target tersimpan | Pass/Fail |
| 2 | Create browser session | target valid | sesi browser aktif | Pass/Fail |
| 3 | DOM extraction | halaman dengan button/input/link | top-K kandidat terbentuk | Pass/Fail |
| 4 | Environment reset | seed tertentu | observation awal valid | Pass/Fail |
| 5 | Environment step click | action klik valid | DOM berubah atau event tercatat | Pass/Fail |
| 6 | Environment step type | input + template teks | nilai input terisi | Pass/Fail |
| 7 | Retry stale/intercepted | DOM dinamis / elemen overlap | retry sukses atau error terklasifikasi | Pass/Fail |
| 8 | Stagnation detector | histori repetitif | `is_stagnant=true` | Pass/Fail |
| 9 | Semantic rule engine | halaman login sintetis | saran klik+isi email/password | Pass/Fail |
| 10 | Semantic LLM parse | halaman + schema | JSON valid ter-*parse* | Pass/Fail |
| 11 | Checkpoint save/load | model setelah rollout | training bisa di-*resume* | Pass/Fail |
| 12 | Report generation | beberapa run selesai | ringkasan perbandingan terbentuk | Pass/Fail |

**Rencana eksperimen kinerja** yang direkomendasikan:

- Varian: `random`, `ppo`, `ppo_semantic`
- Target: `target_A`, `target_B`
- Seed: minimal 5 seed per varian per target
- Budget: 30 menit atau 1500 step per seed
- Headless: `true`
- Browser: Chrome/Chromium; Firefox opsional untuk validasi lintas browser
- Warmup: 1 run smoke sebelum eksperimen dicatat
- Dedup kegagalan: hash dari `failure_class + normalized_url_path + normalized_message + stack_top`

Karena **coverage absolut** untuk aplikasi black-box nyata sulit diketahui, gunakan **relative coverage** berbasis gabungan discovery antar-varian. Definisi yang saya sarankan:

\[
RC(v,t)=\frac{|S_{v,t}|}{\left|\bigcup_{v' \in V} S_{v',t}\right|}
\]

dengan `S_{v,t}` = himpunan *state fingerprint* unik yang ditemukan varian `v` pada target `t`, dan `V` = seluruh varian yang diuji pada target yang sama. Tambahkan pula `Element Coverage` berbasis fingerprint elemen interaktif unik dan `Failure Count` berbasis dedup fingerprint.

**Rumus evaluasi utama**:

\[
\text{Improvement}(M)=\frac{M_{\text{usulan}}-M_{\text{baseline}}}{M_{\text{baseline}}+\epsilon}\times 100\%
\]

\[
\text{Escape Success Rate}=\frac{\#\text{semantic recovery berhasil}}{\#\text{semantic invocation}}
\]

\[
\text{Stagnation Reduction}=\frac{\text{StagnationRate}_{\text{baseline}}-\text{StagnationRate}_{\text{usulan}}}{\text{StagnationRate}_{\text{baseline}}+\epsilon}\times 100\%
\]

dengan `ε = 1e-9` hanya untuk menghindari pembagian nol pada baseline yang sangat kecil.

**Template tabel hasil eksperimen**:

| Target | Varian | Seeds | Unique States (mean±std) | Relative Coverage | Unique Elements | Unique App Failures | Stagnation Rate | Escape Success | Catatan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| target_A | random | 5 | — | — | — | — | — | — | isi saat eksperimen |
| target_A | ppo | 5 | — | — | — | — | — | — | isi saat eksperimen |
| target_A | ppo_semantic | 5 | — | — | — | — | — | — | isi saat eksperimen |
| target_B | random | 5 | — | — | — | — | — | — | isi saat eksperimen |
| target_B | ppo | 5 | — | — | — | — | — | — | isi saat eksperimen |
| target_B | ppo_semantic | 5 | — | — | — | — | — | — | isi saat eksperimen |

**Template tabel komparasi baseline vs usulan**:

| Metrik | PPO baseline | PPO + Semantic | Delta absolut | Delta % | Keputusan |
|---|---:|---:|---:|---:|---|
| Relative Coverage | — | — | — | — | Accept/Reject |
| Unique App Failures | — | — | — | — | Accept/Reject |
| Stagnation Rate | — | — | — | — | Accept/Reject |
| Escape Success Rate | NA | — | — | — | Monitor |
| Action Success Rate | — | — | — | — | Accept/Reject |
| Crash-free Runs | — | — | — | — | Accept/Reject |

**Jadwal tugas mingguan tiga bulan**:

| Minggu | Periode | Fokus utama | Deliverable |
|---|---|---|---|
| W1 | 27 Apr – 3 Mei 2026 | finalisasi kontrak data, repo bootstrap, CLI/API dasar | repo awal + schemas + config format |
| W2 | 4 – 10 Mei 2026 | WebDriver manager, smoke test browser, target registration | browser session stabil |
| W3 | 11 – 17 Mei 2026 | DOM extractor utama + normalisasi elemen | snapshot halaman + candidate list |
| W4 | 18 – 24 Mei 2026 | GUI environment `reset/step`, reward model awal | env berjalan end-to-end |
| W5 | 25 – 31 Mei 2026 | baseline random/heuristic + artifact capture | baseline smoke + screenshot/dom dump |
| W6 | 1 – 7 Jun 2026 | integrasi PPO + checkpoint store | training baseline PPO |
| W7 | 8 – 14 Jun 2026 | tuning observation/action map + failure dedup | PPO baseline stabil |
| W8 | 15 – 21 Jun 2026 | stagnation detector + semantic rule engine | recovery tanpa LLM |
| W9 | 22 – 28 Jun 2026 | integrasi semantic assistant via structured outputs | PPO+semantic v1 |
| W10 | 29 Jun – 5 Jul 2026 | observability, DB/report, deployment Compose | dashboard metrik + report JSON |
| W11 | 6 – 12 Jul 2026 | black-box test lengkap + eksperimen multi-seed | tabel hasil awal |
| W12 | 13 – 19 Jul 2026 | analisis, perbandingan baseline, hardening, dokumentasi final | laporan akhir + checklist release |

**Checklist deliverable per milestone**:

- [ ] **Milestone fondasi**: schemas, config loader, target registry, browser smoke test.
- [ ] **Milestone environment**: DOM extractor, action mapper, `gym.Env`, baseline random.
- [ ] **Milestone agen**: PPO training, checkpointing, evaluator baseline.
- [ ] **Milestone semantik**: stagnation detector, rule engine, LLM mode, structured parse.
- [ ] **Milestone eksperimen**: multi-seed runs, relative coverage, dedup failures.
- [ ] **Milestone rilis internal**: Docker Compose, README operator, CI, report final.

**Tabel risiko dan mitigasi**:

| Risiko | Dampak | Mitigasi yang disarankan |
|---|---|---|
| DOM dinamis menyebabkan `stale element` | aksi gagal tinggi | relokasi elemen berdasarkan UID/fingerprint, explicit wait, retry terbatas |
| Elemen tertutup modal/animasi | klik terintersep | `wait until clickable`, scroll ke view, cooldown animasi |
| Action space terlalu besar | PPO tidak stabil | top-K kandidat, ranking elemen, invalid action masking |
| BiDi/CDP tidak konsisten antar browser | fitur enrichers rapuh | extractor utama tetap `execute_script`/WebDriver biasa |
| Browser-driver mismatch | run tidak bisa mulai | containerized Selenium/Grid atau Selenium Manager; smoke test di CI |
| LLM rate limit / timeout | semantic layer macet | cooldown, cache, exponential backoff, fallback rule engine |
| JSON semantic invalid | recovery gagal | `responses.parse`, schema ketat, 1 repair retry lalu fallback |
| Data sensitif ikut terkirim ke LLM | risiko privasi | redaksi `password`, token, email nyata; hanya kirim atribut whitelisted |
| False positive bug dari noise otomasi | evaluasi bias | pisahkan `APP_*` vs `AUTOMATION_*` failure class |
| Logging multi-proses ke file sama | log korup | satu JSONL per process/run; agregasi pasca-run |
| Target memakai CAPTCHA/anti-bot | blokir eksplorasi | tandai out-of-scope v1 atau siapkan bootstrap manual |
| Reproduksibilitas rendah antar-seed | analisis sulit | simpan seed, config, target version, dan snapshot environment awal |

Dokumen ini sengaja dibuat agar bisa langsung dieksekusi oleh AI agent tanpa menunggu spesifikasi tambahan: kontrak modul telah didefinisikan, jalur implementasi telah diurutkan, *quality gates* sudah ditetapkan, dan fallback disiapkan untuk kondisi tanpa LLM API. Jika target web spesifik masih belum diputuskan saat implementasi dimulai, AI agent harus memulai dari **satu benchmark smoke env** dan **satu aplikasi staging nyata** agar baseline, observability, dan semantic scaffolding dapat divalidasi lebih awal. Riset web-RL sebelumnya menunjukkan bahwa desain eksplorasi yang baik—baik melalui *workflow-guided exploration*, reward yang meniru pola tester manusia, maupun model yang lebih kuat—memang berkontribusi pada efisiensi dan cakupan eksplorasi; desain usulan di sini menempatkan semantik sebagai *recovery amplifier* di atas PPO, bukan pengganti policy RL. citeturn18view0turn18view3turn13view1