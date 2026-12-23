# Panduan unggah (hapus berkas ini sebelum push jika tidak perlu)

DIUNGGAH: README.md, LICENSE, requirements.txt, .gitignore, src/, notebooks/, results/ (CSV/teks hasil), Dataset/README.md

TIDAK DIUNGGAH (sudah di .gitignore atau di luar folder ini):
- Dataset/*.csv (final_dataset, train/val/test, empat CSV mentah) dan *_embed.pt: lisensi dataset melarang redistribusi
- Dataset/Saved_Model/best_model.pth dan Dataset/training_plots/: besar dan turunan data; bila perlu beri lewat GitHub Releases atau "on request"
- Naskah (PDF/tex/docx) dan berkas rekomendasi: bukan bagian kode
