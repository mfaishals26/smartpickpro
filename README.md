# SmartPick Pro

Aplikasi rekomendasi smartphone berbasis Streamlit yang menggabungkan prediksi kategori harga dengan pemeringkatan kecocokan kebutuhan pengguna.

## Fitur

- Dashboard ringkasan dataset dan distribusi kategori harga.
- Rekomendasi untuk Gaming, Fotografi, Multimedia, Produktivitas, dan penggunaan Harian.
- Filter budget, RAM minimum, storage minimum, baterai minimum, dan merek.
- Random Forest untuk klasifikasi kategori harga (Budget, Mid-Range, High-End, Flagship).
- Ranking rekomendasi berbasis skor kecocokan kebutuhan dan pemenuhan spesifikasi.
- Evaluasi model pada holdout test set 20%: accuracy, classification report, confusion matrix, dan feature importance.
- Perbandingan smartphone dan katalog dengan pencarian serta filter.
- Kurs EUR/IDR dapat diubah dari sidebar.

## Cara menjalankan

Disarankan menggunakan Python 3.10 atau lebih baru.

```bash
git clone https://github.com/mfaishals26/smartpickpro.git
cd smartpickpro
python -m venv .venv
```

Aktifkan virtual environment, lalu jalankan:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Pastikan file `gsm_cleaned_final.csv` berada di folder yang sama dengan `app.py`.

## Alur sistem

1. Dataset dibaca dan dibersihkan. Harga EUR yang tidak valid atau rusak akan dipulihkan dari kolom harga mentah jika formatnya dapat dikenali.
2. Kategori harga dibentuk dari harga EUR yang sudah dibersihkan: Budget (< €200), Mid-Range (€200–<€400), High-End (€400–<€700), dan Flagship (≥ €700).
3. Random Forest dilatih menggunakan RAM, storage, dan kapasitas baterai untuk memprediksi kategori harga.
4. Saat pengguna mengisi kebutuhan dan batas spesifikasi, aplikasi menyaring perangkat berdasarkan budget.
5. Kandidat diberi skor kesesuaian berdasarkan kebutuhan (Gaming/Fotografi/Multimedia/Produktivitas/Harian), pemenuhan spesifikasi minimum, dan efisiensi budget.

## Catatan metodologi dan keterbatasan

- Model ML yang saat ini digunakan memprediksi **kategori harga**, bukan kategori kebutuhan pengguna.
- Kategori kebutuhan dipakai pada lapisan scoring berbasis aturan dan bobot fitur. Skor tersebut merupakan heuristik, bukan hasil pelatihan model supervised untuk preferensi pengguna.
- Skor chipset, kamera, dan layar diturunkan dari teks spesifikasi yang tersedia; kualitas komponen tidak selalu dapat disimpulkan sempurna dari teks.
- Harga dataset merupakan harga referensi historis dalam EUR. Konversi ke Rupiah adalah estimasi berdasarkan kurs yang diatur pengguna, bukan harga toko Indonesia real-time.
- Evaluasi holdout mengukur klasifikasi kategori harga, bukan kualitas rekomendasi atau kepuasan pengguna. Evaluasi rekomendasi memerlukan data preferensi/rating pengguna atau penilaian ahli.

## Struktur repository

```
smartpickpro/
├── app.py
├── gsm_cleaned_final.csv
├── requirements.txt
└── README.md
```
