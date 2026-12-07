# Modul 10: Klasifikasi Citra Menggunakan Transfer Learning VGG16 dan Stratified K-Fold Cross Validation

## Tujuan

Setelah praktikum, mahasiswa mampu:

1. Membedakan CNN yang dilatih dari awal dan transfer learning.
2. Menjelaskan fungsi pretrained VGG16, frozen feature extractor, dan classifier.
3. Menggunakan preprocessing yang sesuai dengan VGG16.
4. Mengevaluasi classifier menggunakan Stratified K-Fold dan test set terpisah.
5. Membandingkan konfigurasi classifier serta melakukan prediksi foto sendiri.

## Persiapan

- Google Colab gratis; gunakan GPU jika tersedia. CPU dapat digunakan, tetapi ekstraksi fitur bisa lebih lambat.
- Dataset CIFAR-10 dan bobot ImageNet diunduh otomatis saat pertama dijalankan. Pastikan koneksi internet tersedia.
- Buat notebook `NIM_Nama_Modul10_Latihan.ipynb`.
- Alokasi usulan: 90 menit (teori 15, praktik 55, latihan dan awal tugas 20 menit).

!!! note "Fokus modul"
    VGG16 dibekukan seluruhnya. Ekstraksi fitur dilakukan satu kali agar tidak perlu menjalankan VGG16 berulang pada setiap fold. Hanya classifier baru yang dilatih. Fine-tuning tidak dilakukan pada modul ini.

---

# Dasar Teori

## 1. Transfer learning

Pada Modul 09, CNN mempelajari bobot dari awal. Pada transfer learning, bobot model yang telah dilatih pada dataset lain digunakan kembali. VGG16 telah dilatih pada ImageNet untuk klasifikasi citra. Pola seperti tepi dan tekstur yang dipelajari dapat berguna untuk tugas baru, tetapi tidak menjamin hasil lebih baik.

| Training from scratch | Transfer learning (feature extraction) |
|---|---|
| Bobot CNN mulai dari inisialisasi baru | Bobot VGG16 berasal dari ImageNet |
| CNN dan classifier dilatih | VGG16 tetap, classifier baru dilatih |
| Modul 09 | Modul 10 |

## 2. Struktur VGG16

VGG16 asli memiliki 13 convolution layer dan 3 fully connected layer berbobot. Lima blok convolution menggunakan kernel 3 × 3 dan max pooling 2 × 2. Pada praktikum, classifier asli ImageNet tidak digunakan (`include_top=False`). Input 32 × 32 RGB dipertahankan untuk menghemat komputasi. Arsitektur asli umumnya memakai input 224 × 224; ukuran kecil ini adalah adaptasi praktikum dan dapat membatasi kualitas fitur.

| Bagian | Jumlah convolution | Output setelah pooling |
|---|---:|---|
| Input | – | 32 × 32 × 3 |
| Blok 1 | 2 | 16 × 16 × 64 |
| Blok 2 | 2 | 8 × 8 × 128 |
| Blok 3 | 3 | 4 × 4 × 256 |
| Blok 4 | 3 | 2 × 2 × 512 |
| Blok 5 | 3 | 1 × 1 × 512 |
| Global Average Pooling | – | 512 |
| Dense + ReLU | – | 64 |
| Dense + Softmax | – | 10 |

VGG16 tanpa classifier asli memiliki 14.714.688 parameter. Semua parameter tersebut frozen. Classifier baru memiliki (512 × 64 + 64) + (64 × 10 + 10) = 33.482 parameter trainable.

## 3. Feature extraction dan fine-tuning

- **Feature extraction:** bobot pretrained tetap, hanya classifier baru belajar.
- **Fine-tuning:** sebagian atau seluruh bobot pretrained ikut diperbarui, biasanya dengan learning rate kecil dan kebutuhan komputasi lebih tinggi.

Alur praktikum: citra → preprocessing VGG16 → VGG16 frozen → vektor 512 fitur → classifier baru → 10 probabilitas kelas.

## 4. Preprocessing VGG16

Berbeda dari Modul 09, pixel tidak dibagi 255. `preprocess_input` VGG16 menerima nilai pixel RGB 0–255, mengubah urutan channel ke BGR, dan mengurangi mean channel ImageNet. Gunakan preprocessing yang sama untuk data training, validation, test, dan foto sendiri.

## 5. Stratified K-Fold Cross Validation

Data pengembangan dibagi menjadi 3 fold dengan proporsi kelas yang relatif sama. Pada tiap iterasi, dua fold digunakan untuk melatih classifier baru dan satu fold untuk validasi. Laporkan mean dan standar deviasi accuracy antar-fold. Test set terpisah hanya digunakan setelah konfigurasi ditetapkan.

Ekstraksi fitur VGG16 boleh dilakukan sebelum pembagian fold karena model dan preprocessing sudah tetap, tidak belajar statistik dari data CIFAR-10. Jika backbone dilatih ulang atau digunakan preprocessing yang perlu di-fit dari dataset, proses tersebut wajib dilakukan hanya menggunakan data training masing-masing fold untuk menghindari leakage.

---

# Latihan Praktikum

Ketik kode secara berurutan di Google Colab, simpan output, dan jawab pertanyaan di akhir setiap bagian dalam text cell.

## 1. Membaca dataset

Import library dan cek GPU.

![Kode import](assets/modul10/01_import.png)

Ambil subset stratified 2.000 citra dari training resmi dan 500 citra dari test resmi CIFAR-10. Subset digunakan agar praktikum lebih ringan. Jangan gunakan test untuk pemilihan model.

![Kode data](assets/modul10/02_data.png)

![Kode visualisasi](assets/modul10/03_visual.png)

**Pertanyaan latihan:** Berapa jumlah citra per kelas pada subset pengembangan? Berapa ukuran satu citra?

## 2. Menggunakan pretrained VGG16 dan mengekstraksi fitur

Unduh bobot ImageNet, hilangkan classifier asli, dan bekukan backbone. Perhatikan output `summary()`.

![Kode VGG16](assets/modul10/04_vgg.png)

Ekstraksi fitur dilakukan satu kali. Vektor fitur disimpan dalam variabel `F` sehingga dapat digunakan kembali pada setiap fold.

![Kode ekstraksi fitur](assets/modul10/05_features.png)

**Pertanyaan latihan:** Berapa shape `F`? Mengapa tidak menggunakan pembagian pixel dengan 255 seperti Modul 09? Apa arti `base.trainable = False`?

## 3. Melatih classifier menggunakan Stratified K-Fold

Buat classifier dengan 64 neuron hidden layer dan 10 output softmax.

![Kode classifier](assets/modul10/06_head.png)

Gunakan 3 fold dan 8 epoch. Setiap fold harus memiliki classifier baru; jangan meneruskan bobot classifier dari fold sebelumnya. Fungsi `run_cv` dapat digunakan kembali pada tugas.

![Kode CV](assets/modul10/07_cv.png)

**Pertanyaan latihan:** Berapa jumlah trainable parameters classifier? Mengapa classifier harus dibuat ulang pada setiap fold?

## 4. Evaluasi model

Bandingkan accuracy antar-fold dan amati grafik training/validation pada fold pertama.

![Kode grafik](assets/modul10/08_curves.png)

Setelah konfigurasi baseline ditetapkan, latih classifier baru pada seluruh data pengembangan. Ekstraksi fitur test dan evaluasi menggunakan classifier final, bukan classifier fold terakhir.

![Kode test](assets/modul10/09_test.png)

**Pertanyaan latihan:** Laporkan mean, standar deviasi CV, dan test accuracy. Sebutkan satu pasangan kelas yang sering tertukar beserta jumlahnya. Apakah hasil CV dan test harus sama? Jelaskan.

## 5. Prediksi citra sendiri

Unggah satu JPG/PNG yang termasuk salah satu kelas CIFAR-10. Foto diproses seperti data training, kemudian diprediksi oleh classifier final. Jalankan ulang cell untuk mencoba foto lain; tidak diperlukan training ulang.

![Kode upload](assets/modul10/10_upload.png)

**Pertanyaan latihan:** Apakah prediksi sesuai dengan objek? Berapa confidence-nya? Sebutkan satu faktor yang dapat memengaruhi hasil prediksi.

!!! warning "Keterbatasan"
    Model hanya menghasilkan salah satu dari 10 kelas CIFAR-10, termasuk ketika foto berasal dari luar kelas tersebut. Confidence softmax bukan jaminan prediksi benar. Ukuran input 32 × 32 dan subset kecil membatasi informasi visual.

---

# Tugas Praktikum

Buat notebook terpisah `NIM_Nama_Modul10_Tugas.ipynb`. Gunakan data dan preprocessing yang sama dengan latihan. Gunakan kembali kode bagian 1–3, tetapi jangan melakukan evaluasi test sebelum pemilihan konfigurasi selesai. Ekstraksi fitur pengembangan cukup dilakukan satu kali dalam notebook tugas.

1. Bandingkan Model A (`run_cv(64)`) dan Model B (`run_cv(128)`). Gunakan `splits`, jumlah epoch, batch size, optimizer, dan seed yang sama. Jangan melakukan fine-tuning VGG16.
2. Tampilkan summary classifier masing-masing model dan catat jumlah trainable parameters. Jelaskan perbedaan struktur classifier.
3. Buat tabel accuracy setiap fold, mean accuracy, dan standar deviasi untuk kedua model. Buat grafik perbandingan accuracy antar-fold.
4. Pilih model dengan mean CV accuracy tertinggi (jika sama, pilih model dengan parameter lebih sedikit). Gunakan `train_final` dengan jumlah neuron model terpilih. Ekstrak `F_test` dari `X_test`, lalu evaluasi model terpilih dengan `evaluate_head`. Untuk prediksi foto sendiri, simpan classifier terpilih sebagai `final_head` dan gunakan kode upload pada latihan. Jangan mengulang pemilihan berdasarkan hasil test atau foto sendiri.
5. Tulis kesimpulan 3–5 kalimat berdasarkan hasil: apakah classifier lebih besar selalu lebih baik? Sebutkan satu keterbatasan eksperimen. Bandingkan konsep transfer learning dengan training from scratch, bukan mengklaim keunggulan accuracy atas Modul 09 karena ukuran data dan protokol evaluasi berbeda.

!!! warning "Ketentuan"
    Jika CPU lambat, asisten dapat menetapkan subset lebih kecil (misalnya 1.000 citra pengembangan dan 300 test) sebelum eksperimen dimulai. Gunakan ukuran yang sama untuk kedua model dan laporkan perubahan. Jangan mengubah konfigurasi berdasarkan test set.

## Pengumpulan

Kumpulkan dua notebook berbeda, lengkap dengan output dan jawaban:

- `NIM_Nama_Modul10_Latihan.ipynb`
- `NIM_Nama_Modul10_Tugas.ipynb`

## Referensi

- [Keras: VGG16 dan VGG19](https://keras.io/api/applications/vgg/)
- [Keras: Transfer learning & fine-tuning](https://keras.io/guides/transfer_learning/)
- [Keras: CIFAR-10](https://keras.io/api/datasets/cifar10/)
- [Scikit-learn: StratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html)
