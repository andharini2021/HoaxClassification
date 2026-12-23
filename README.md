# Klasifikasi Berita Hoaks Indonesia: IndoBERT (frozen) + LSTM

Kode pendamping naskah *Klasifikasi Berita Hoaks Bahasa Indonesia dengan LSTM menggunakan Embedding Kontekstual IndoBERT*
(CI2A 2027). Penulis: Ari Basuki, Harits Putra Junaidi, Andharini Dwi Cahyani (Universitas Trunodjoyo Madura).

## Ringkasan metode
- Data: Kaggle "Deteksi Berita Hoaks Indo", 23.918 teks (11.777 hoaks dari TurnBackHoax; 12.141 valid dari Kompas, Antara, Detik).
- Split 70/15/15 berstrata, `random_state=42`.
- Fitur: `indobenchmark/indobert-base-p1` dibekukan, keadaan tersembunyi terakhir 128 x 768 per teks.
- Model: satu LSTM searah + lapisan linear. Grid search 243 konfigurasi (lr x batch x dropout x unit x epoch).
- Konfigurasi terbaik #240: lr 5e-5, batch 64, dropout 0,3, 128 unit, 15 epoch; akurasi uji 0,9836 (satu kali jalan).

## Isi repositori
| Path | Isi | Bagian di naskah |
|---|---|---|
| `notebooks/01_pipeline_indobert_lstm_gridsearch.ipynb` | Alur utama: EDA, penggabungan data, split, embedding IndoBERT, grid search, evaluasi model terbaik/terburuk (notebook asli Harits, hanya sel path yang diubah) | Metode, Hasil grid search |
| `notebooks/02_ablation_padding_mask_10seeds.ipynb` | Ablasi padding/mask, varian A/B/C, seed 1-10 (butuh GPU) | Analisis padding |
| `src/baselines_classical.py` | Naive Bayes (BoW dan TF-IDF), regresi logistik, SVM linear; 5 seed | Perbandingan baseline |
| `src/baseline_lstm_scratch.py` | LSTM tanpa BERT (embedding dilatih dari nol); 3 seed | Perbandingan baseline |
| `src/source_cue_analysis.py` | Pohon keputusan dari panjang teks dan frekuensi kata (facebook, ujar, dst.) | Keterbatasan: petunjuk sumber |
| `results/` | Keluaran CSV/teks dari semua di atas (lihat tabel bawah) | Tabel dan angka di naskah |
| `Dataset/README.md` | Cara mendapatkan data | |

## Cara menjalankan
```bash
pip install -r requirements.txt
# 1) letakkan data di Dataset/ (lihat Dataset/README.md)
python src/baselines_classical.py --data Dataset/final_dataset.csv --out results/baselines_classical.csv
python src/baseline_lstm_scratch.py --data Dataset/final_dataset.csv --out results/baseline_lstm_scratch.csv
python src/source_cue_analysis.py   --data Dataset/final_dataset.csv --out results/source_cue_analysis.txt
```
Notebook 01 dan 02 dijalankan di Colab (GPU). Notebook 01 memakai jalur relatif `Dataset/...`,
jadi jalankan dari akar repositori (di Colab: ubah `BASE_PATH` pada sel pertama).

## Hasil yang tersimpan (`results/`)
| File | Isi | Status reproduksi |
|---|---|---|
| `grid_search_results.csv` | 243 konfigurasi grid search (keluaran notebook 01) | Berkas asli dari Harits, tidak dijalankan ulang |
| `ablation_mask_results_seeds1_10.csv` | Varian A/B/C x seed 1-10: akurasi uji A 0,9800 +- 0,0023; B 0,9830 +- 0,0019; C 0,9852 +- 0,0015 | Hasil jalan Colab GPU asli (seed 1-3 dan 4-10 dalam dua jalan, digabung) |
| `baselines_classical.csv` | NB, LR, SVM x 5 seed | Skrip di `src/` dijalankan ulang dan cocok persis dengan berkas ini |
| `baseline_lstm_scratch.csv` | LSTM tanpa BERT, seed 1-3 (akurasi uji 0,9671 / 0,9713 / 0,9724) | Dijalankan ulang oleh `src/baseline_lstm_scratch.py` (seed 1-3, CPU) dan disimpan di `baseline_lstm_scratch_rerun.csv`: akurasi uji 0,9707 / 0,9699 / 0,9696 (rata-rata 0,9701). Per seed tidak persis sama dengan CSV lama (0,9671 / 0,9713 / 0,9724; rata-rata 0,9703) karena skrip asli tidak tersimpan dan tokenisasi/panjang maks. ditebak ulang; rata-ratanya hampir sama. Angka di naskah memakai CSV lama |
| `source_cue_analysis.txt` | Akurasi pohon keputusan dari panjang karakter 0,885; frekuensi kata per kelas | Skrip dijalankan; cocok dengan naskah |

## Catatan kejujuran
- **Tidak ada seed torch pada notebook 01.** Angka 0,9836 satu kali jalan tidak dijamin persis sama saat diulang;
  naskah melaporkan sebaran lewat ablasi 10 seed (varian A = rancangan naskah).
- Pada notebook 01, sel pemuatan ulang model (sel 64, dalam komentar) memakai `dropout=0.5`, sedangkan konfigurasi terbaik memakai 0,3. Tidak berpengaruh saat evaluasi.
- Split berstrata memakai `random_state=42` di semua skrip. Seed pada ablasi dan baseline hanya mengubah inisialisasi dan urutan batch.
- Akurasi tinggi sebagian mencerminkan petunjuk sumber (panjang teks dan kata gaya sumber), bukan hanya isi hoaks; lihat `src/source_cue_analysis.py` dan bagian Keterbatasan naskah.

## Lisensi
- **Kode**: MIT (`LICENSE`).
- **Dataset tidak termasuk dan tidak boleh diunggah ulang.** Halaman Kaggle (dibaca 23 Des 2026) menyatakan lisensi
  "Custom - Research and Education Only": tidak untuk penggunaan komersial atau redistribusi publik; hak cipta berita
  tetap milik Antaranews, Kompas, Detik, dan TurnBackHoax.id; atribusi ke sumber asli dan pembuat dataset
  (Mochamad Abdul Azis) wajib. Unduh sendiri dari Kaggle.
