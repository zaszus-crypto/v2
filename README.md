# v2 — Bot Sinyal XAUUSD (GitHub Actions)

Repo ini berisi bot sinyal XAUUSD yang jalan otomatis di GitHub Actions.
Tidak perlu klik apa pun; semua jalan terjadwal dan mengirim sinyal ke Telegram.

## Daftar bot

| Bot | File | Workflow | Jadwal | State | Status |
|---|---|---|---|---|---|
| XAUUSD Signal Bot | `botmain.py` | `botmain.yml` | per jam :23 & :53 UTC + rantai run ~5 mnt | `trading_signals.db` (commit ke main) | AKTIF |
| AURUM EV Engine | `aurum/aurum.py` | `aurum.yml` | per jam :41 UTC + rantai run ~5 mnt | `aurum_signals.db` (commit ke main) | AKTIF |
| Dead-Man Alert | - | `deadman.yml` | per jam :37 UTC | - | AKTIF |
| XAUUSD Quant Bot (versi lama) | `bot.py` | `bot.yml` | manual saja | cache Actions | NONAKTIF |
| AGI Scanner (Gemini) | `main.py` | `main.yml` | manual saja | - | NONAKTIF |

Bot versi lama (`bot.py`) dan pemindai Gemini (`main.py`) dimatikan otomatisnya pada
10 Des 2026 karena memakai token Telegram yang sama dengan bot utama: risiko sinyal
ganda, dan perintah /check bisa saling dimakan. Keduanya bisa dijalankan manual dari
tab Actions, atau diaktifkan lagi dengan mengembalikan trigger jadwalnya.

## Dead-Man Alert (alarm bot mati)

Setiap jam tepat :37 UTC, workflow `Dead-Man Alert` menghitung usia commit state terakhir
tiap bot di branch main. Kalau ada bot yang diam lebih dari 90 menit, alarm dikirim ke Telegram.

Yang perlu Anda lakukan kalau alarm berbunyi:
1. Buka tab **Actions** di repo ini.
2. Cari workflow bot yang disebut alarm, lihat run paling atas yang merah.
3. Tekan **Re-run** pada run gagal itu, atau tunggu jadwal jam berikutnya.
4. Kalau gagal terus, kemungkinan sumber data (Yahoo/Swissquote) sedang down. Bot akan
   pulih sendiri begitu data kembali.

## Aturan main (jangan dilanggar)

- Produksi hanya dari branch `main`. Pull request hanya untuk selfcheck, tidak mengirim sinyal.
- State database dikomit ke `main` oleh bot (bukan oleh manusia). Jangan edit manual.
- Push state sudah tahan konflik: kalau bot lain baru saja mendorong commit, bot akan
  rebase lalu mencoba mendorong lagi, jadi state tidak hilang.
- Sinyal hanya dikirim kalau selfcheck lolos dan data kalibrasi sehat.
- Jadwal cron memakai menit tidak bulat (:23/:53/:41/:37) karena menit bulat
  dan cron cepat (*/5, */10) terbukti sering dibuang penjadwal GitHub.

## Gerbang berita & CI

- Sinyal tidak dikirim dalam +/- 45 menit dari berita berdampak tinggi USD
  (kalender ForexFactory mingguan). Kalau feed kalender mati, bot tetap jalan
  (fail-open) dan mencatat peringatan di log audit; setelah 12 kegagalan
  beruntun, pengecekan berita diistirahatkan 7 hari.
- Workflow `CI Tests` jalan tiap ada perubahan kode: cek sintaks semua modul,
  unit test, dan selfcheck kedua bot. Kalau gagal, issue "CI GAGAL" dibuat
  otomatis di repo ini dan alarm dikirim ke Telegram.

## Kejujuran matematis

Angka performa (winrate, PF, MaxDD) hanya dari log backtest harian di `forensic_audit.log`
dan `aurum_audit.log`. Belum ada bukti profit factor live yang stabil. Angka backtest
BUKAN janji profit. Risiko per trade: bot utama 0,5% ekuitas, AURUM 0,5% ekuitas.
