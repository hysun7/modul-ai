# Modul 09: Klasifikasi Citra Menggunakan Convolutional Neural Network (CNN)

## Tujuan

Setelah praktikum, mahasiswa mampu:

1. Menyiapkan dataset citra RGB untuk klasifikasi multikelas.
2. Menjelaskan fungsi convolution, ReLU, pooling, flatten, dan dense layer.
3. Membangun dan melatih CNN sederhana menggunakan Keras.
4. Membaca grafik training/validation serta mengevaluasi model menggunakan accuracy dan confusion matrix.
5. Membandingkan dua konfigurasi CNN berdasarkan data validation.
6. Melakukan prediksi terhadap citra yang diunggah sendiri dan memahami keterbatasan model.

## Persiapan

- Google Colab; pilih runtime GPU jika tersedia (CPU juga dapat digunakan, tetapi lebih lambat).
- Dataset CIFAR-10 diunduh otomatis melalui Keras saat pertama kali dijalankan.
- Buat notebook `NIM_Nama_Modul09_Latihan.ipynb`.
- Alokasi praktikum: 90 menit (teori 15, praktik 55, latihan dan awal tugas 20 menit).

!!! note "Fokus modul"
    CNN dilatih dari awal, tanpa pretrained model dan tanpa K-Fold. Transfer learning akan dipelajari pada modul berikutnya.

---

# Dasar Teori

## 1. Dari MLP menuju CNN

Pada MLP, citra dapat diratakan menjadi vektor. Citra RGB 32 × 32 memiliki 3.072 nilai input. CNN mempertahankan susunan spasial citra saat mengekstraksi pola, sehingga dapat mempelajari pola lokal seperti tepi dan tekstur. Kernel CNN dipelajari selama training, berbeda dari filter tetap pada Modul 08.

## 2. Convolution dan feature map

Kernel 3 × 3 bergerak pada area lokal citra. Setiap filter menghasilkan satu feature map. Untuk input RGB, filter pada layer pertama memiliki kedalaman 3 channel. Jika terdapat 16 filter, keluaran memiliki 16 channel. `padding='same'` dengan stride 1 mempertahankan tinggi dan lebar.

ReLU mengubah nilai negatif menjadi nol dan memungkinkan jaringan mempelajari hubungan nonlinear.

## 3. Max pooling

Max pooling 2 × 2 dengan stride 2 mengambil nilai terbesar dari setiap area 2 × 2. Ukuran 32 × 32 menjadi 16 × 16; jumlah channel tetap. Pooling mengurangi ukuran representasi tetapi dapat membuang sebagian informasi detail.

Contoh:

| 1 | 7 |
|---|---|
| 3 | 4 |

Hasil max pooling: **7**.

## 4. Arsitektur CNN

| Layer | Output (tanpa dimensi batch) | Fungsi |
|---|---|---|
| Input | 32 × 32 × 3 | Citra RGB |
| Conv2D, 16 filter | 32 × 32 × 16 | Ekstraksi pola lokal |
| MaxPooling2D | 16 × 16 × 16 | Pengurangan ukuran |
| Conv2D, 32 filter | 16 × 16 × 32 | Ekstraksi pola lanjutan |
| MaxPooling2D | 8 × 8 × 32 | Pengurangan ukuran |
| Flatten | 2.048 | Mengubah feature map ke vektor |
| Dense, 64 | 64 | Menggabungkan fitur |
| Dense, 10 + softmax | 10 | Probabilitas 10 kelas |

Softmax menghasilkan probabilitas yang jumlahnya mendekati 1. Kelas prediksi dipilih dengan `argmax`.

## 5. Parameter pelatihan

| Parameter | Arti |
|---|---|
| filters | Jumlah feature map keluaran convolution |
| kernel_size | Ukuran area lokal yang diproses |
| activation | Fungsi nonlinear, misalnya ReLU |
| epochs | Jumlah putaran pelatihan terhadap training set |
| batch_size | Jumlah contoh per batch pembaruan bobot |
| optimizer | Metode pembaruan bobot, misalnya Adam |
| loss | Ukuran kesalahan yang diminimalkan; sparse categorical crossentropy untuk label kelas integer |

Data training digunakan untuk belajar bobot, validation untuk memantau dan memilih konfigurasi, test untuk evaluasi akhir. Jika training membaik tetapi validation memburuk, model mungkin mengalami overfitting.

---

# Latihan Praktikum

Ketik kode pada Google Colab secara berurutan. Jalankan setiap cell dan simpan output. Jawab pertanyaan di akhir bagian dalam text cell.

## 1. Membaca dan mengamati dataset

Import library.

![Kode 01_import](assets/modul09/01_import.png)

CIFAR-10 memiliki 50.000 citra training resmi dan 10.000 citra testing resmi, masing-masing berukuran 32 × 32 RGB.

![Kode 02_load](assets/modul09/02_load.png)

Tampilkan 10 citra beserta labelnya.

![Kode 03_visual](assets/modul09/03_visual.png)

**Pertanyaan latihan:** Berapa ukuran satu citra, jumlah channel, dan jumlah kelas?

## 2. Membagi dan melakukan preprocessing data

Ambil subset 10.000 citra secara stratified, lalu bagi menjadi 8.000 training dan 2.000 validation. Test resmi tidak ikut training.

![Kode 04_split](assets/modul09/04_split.png)

Ubah pixel menjadi float dan bagi 255 agar rentang menjadi 0–1.

![Kode 05_normalize](assets/modul09/05_normalize.png)

**Pertanyaan latihan:** Tuliskan shape training dan validation. Mengapa nilai pixel dibagi 255?

## 3. Membangun dan melatih CNN

Buat arsitektur dan amati model.summary().

![Kode 06_model](assets/modul09/06_model.png)

Latih model selama 8 epoch. Jika CPU lambat, diskusikan dengan asisten sebelum mengurangi epoch.

![Kode 07_train](assets/modul09/07_train.png)

**Pertanyaan latihan:** Berapa shape setelah pooling kedua? Apa arti 16 dan 32 pada Conv2D?

## 4. Mengamati proses training

Tampilkan accuracy dan loss training/validation.

![Kode 08_curves](assets/modul09/08_curves.png)

**Pertanyaan latihan:** Apakah kurva training dan validation cenderung berdekatan atau menjauh? Jelaskan berdasarkan grafik Anda.

## 5. Evaluasi dan analisis prediksi

Evaluasi model baseline pada test set resmi. Jangan gunakan hasil ini untuk memilih konfigurasi tugas.

![Kode 09_eval](assets/modul09/09_eval.png)

Tampilkan confusion matrix. Baris merupakan kelas aktual dan kolom merupakan kelas prediksi.

![Kode 10_cm](assets/modul09/10_cm.png)

Amati contoh citra yang salah diprediksi.

![Kode 11_predict](assets/modul09/11_predict.png)

**Pertanyaan latihan:** Tuliskan test accuracy, dua kelas yang sering tertukar berdasarkan confusion matrix (sebutkan jumlah), dan satu kemungkinan alasan visual dari contoh salah prediksi.

## 6. Prediksi citra sendiri

Gunakan model CNN yang telah dilatih pada Bagian 3. Siapkan satu foto JPG atau PNG yang menampilkan salah satu objek dari kelas CIFAR-10: pesawat, mobil, burung, kucing, rusa, anjing, katak, kuda, kapal, atau truk. Pilih satu file saat dialog upload muncul.

Kode berikut mengubah foto menjadi RGB, resize ke 32 × 32 pixel, normalisasi ke 0–1, dan menambahkan dimensi batch (1, 32, 32, 3). Model kemudian menghasilkan prediksi kelas dan confidence (skor softmax tertinggi). Training ulang tidak diperlukan.

![Kode 12_upload_predict](assets/modul09/12_upload_predict.png)

Output menampilkan foto asli, nama kelas prediksi, dan confidence dalam persen. Jalankan ulang cell untuk mencoba foto lain.

**Pertanyaan latihan:**

1. Apakah hasil prediksi sesuai dengan objek pada foto?
2. Berapa confidence yang dihasilkan model?
3. Jika prediksi salah, sebutkan satu kemungkinan penyebabnya. Jika benar, sebutkan satu kondisi foto yang mungkin menyulitkan model.

!!! warning "Keterbatasan model"
    Model hanya mengenali 10 kelas CIFAR-10. Foto objek di luar kelas tersebut tetap akan diberi salah satu label yang tersedia. Confidence tinggi tidak menjamin prediksi benar. Perbedaan resolusi, latar belakang, dan distribusi foto sendiri dengan data training dapat memengaruhi hasil.

---

# Tugas Praktikum

Buat notebook terpisah `NIM_Nama_Modul09_Tugas.ipynb`. Gunakan subset, pembagian data, normalisasi, batch size, optimizer, dan jumlah epoch yang sama seperti latihan. Jangan gunakan test set untuk memilih model.

1. Latih dua model dari awal: model A menggunakan `filters=16` dan model B menggunakan `filters=32` pada fungsi `build_model`. Set seed 42 sebelum membangun masing-masing model. Gunakan 8 epoch untuk keduanya.
2. Tampilkan `model.summary()` masing-masing model dan catat jumlah trainable parameters. Jelaskan perubahan jumlah filter dan dampaknya terhadap ukuran feature map.
3. Buat grafik validation accuracy dan validation loss kedua model. Buat tabel perbandingan jumlah parameter, validation accuracy akhir dan validation loss akhir.
4. Pilih model berdasarkan validation accuracy akhir (jika sama, pilih validation loss lebih rendah). Jelaskan pilihan dan apakah model lebih besar selalu lebih baik. Evaluasi model terpilih pada test set dan tampilkan confusion matrix. Hasil test hanya dilaporkan, bukan untuk mengulang pemilihan model.
5. Tuliskan kesimpulan 3–5 kalimat berdasarkan hasil eksperimen, termasuk satu keterbatasan (misalnya subset data, epoch terbatas, atau hanya satu seed).

!!! warning "Ketentuan"
    Jangan mengubah beberapa parameter sekaligus. Perbandingan ini hanya mengubah jumlah filter. Hasil satu eksperimen tidak cukup untuk menyimpulkan bahwa suatu arsitektur selalu unggul.

## Pengumpulan

Kumpulkan dua notebook berbeda, lengkap dengan output dan jawaban:

- `NIM_Nama_Modul09_Latihan.ipynb`
- `NIM_Nama_Modul09_Tugas.ipynb`

## Referensi

- [Keras: CIFAR-10 dataset](https://keras.io/api/datasets/cifar10/)
- [Keras: Conv2D](https://keras.io/api/layers/convolution_layers/convolution2d/)
- [Keras: MaxPooling2D](https://keras.io/api/layers/pooling_layers/max_pooling2d/)
