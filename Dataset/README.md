# Dataset

Data **tidak** disertakan di repositori ini. Sumber: Kaggle, "Deteksi Berita Hoaks Indo"
(diakses 13 Juli 2026). Teks hoaks berasal dari TurnBackHoax; teks valid dari Kompas, Antara, dan Detik.
Hanya teks berita yang sudah dipublikasikan yang dipakai. Pembuat: Mochamad Abdul Azis. Lisensi
Kaggle: *Custom - Research and Education Only* (tidak untuk komersial, tidak untuk redistribusi publik; hak cipta berita tetap milik
sumber). Karena itu data tidak diunggah ke repositori ini.

File yang diharapkan di folder ini:

| File | Dipakai oleh |
|---|---|
| `tbh_cleaned_v3.csv`, `kompas_cleaned_v3.csv`, `antaranews_cleaned_v3.csv`, `detik_cleaned_v3.csv` | `notebooks/01_pipeline_indobert_lstm_gridsearch.ipynb` (membuat `final_dataset.csv`) |
| `final_dataset.csv` (kolom `clean_text`, `label`; 1 = hoaks, 0 = valid; 23.918 baris) | semua skrip di `src/` dan `notebooks/02_...` |

`train.csv`, `val.csv`, `test.csv` dan `*_embed.pt` dibuat oleh notebook 01.
