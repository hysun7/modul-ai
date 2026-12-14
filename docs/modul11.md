# Modul 11: Membangun Chatbot Sederhana

## Tujuan

Setelah menyelesaikan praktikum ini, mahasiswa diharapkan mampu:

1. Membedakan chatbot berbasis machine learning tradisional dengan chatbot generatif.
2. Mengubah teks menjadi fitur numerik menggunakan TF-IDF, melatih classifier, dan mengevaluasi hasilnya.
3. Membangun chatbot berbasis intent menggunakan Logistic Regression.
4. Menggunakan API untuk memperoleh respons dari model bahasa besar (LLM) dengan prompt yang sesuai.
5. Membandingkan ketepatan, kemampuan, serta keterbatasan kedua pendekatan chatbot.

## Persiapan

- Akun Google dan Google Colab. Gunakan runtime CPU (Hardware accelerator: **None**).
- Unduh dataset [chatbot_intents.csv](data/chatbot_intents.csv).
- Buat notebook `NIM_Nama_Modul11_Latihan.ipynb`.
- Sebelum praktikum, siapkan Gemini API key dari [Google AI Studio](https://aistudio.google.com/apikey) dengan project free tier sendiri. Ikuti [Panduan membuat API key Gemini (PDF)](assets/modul11/panduan_api_key_gemini.pdf) dan Langkah B.1 untuk menyimpan key secara aman.
- Alokasi praktikum: 90 menit.

| Kegiatan | Durasi |
|---|---:|
| Pengantar teori chatbot, NLP, LLM, dan API | 15 menit |
| Bagian A – chatbot berbasis intent | 30 menit |
| Bagian B – chatbot menggunakan Gemini API | 25 menit |
| Bagian C – perbandingan kedua chatbot | 10 menit |
| Pengantar tugas praktikum | 10 menit |

!!! tip "Google Colab Free"
    Bagian A hanya menggunakan CPU. Bagian B menggunakan model yang berjalan di server Google, bukan di Colab, sehingga GPU dan Colab Pro tidak diperlukan. Akses Gemini free tier dan batas kuotanya bergantung pada akun, project, model, serta kebijakan saat praktikum. Jangan aktifkan billing atau gunakan API berbayar demi menyelesaikan modul ini.

!!! warning "Persiapan sebelum kelas"
    Dosen/asisten perlu mengecek model dan free tier pada [halaman pricing](https://ai.google.dev/gemini-api/docs/pricing) serta [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) menjelang praktikum. Gunakan API key dari project pribadi; jangan berbagi satu key untuk seluruh mahasiswa. Jika akses API tidak tersedia, ikuti prosedur alternatif di Bagian C; tetap kerjakan Bagian A.

---

## Dasar Teori

### 1. Apa itu chatbot?

Chatbot merupakan program yang menerima pesan pengguna dan memberi respons. Pada modul ini, kita membuat chatbot bantuan praktikum dengan dua cara.

| Jenis chatbot | Cara kerja |
|---|---|
| Rule-based | Mencocokkan pesan dengan aturan atau kata kunci. |
| Intent-based | Model klasifikasi memprediksi maksud pengguna, kemudian mengambil respons yang disiapkan. |
| Generative | Model generatif membentuk teks jawaban baru berdasarkan masukan dan instruksi. |

![Perbandingan dua pendekatan chatbot](assets/modul11/alur_perbandingan.png)

Pada Bagian A, mahasiswa melatih model klasifikasi sendiri. Pada Bagian B, mahasiswa memanfaatkan LLM yang sudah dilatih oleh penyedia layanan. Kita tidak melakukan training ulang pada LLM.

### 2. Apa itu intent?

Intent adalah maksud atau tujuan dari sebuah pesan. Dua kalimat yang berbeda dapat memiliki maksud yang sama.

| Pesan pengguna | Intent |
|---|---|
| Kapan jadwal praktikum? | jadwal |
| Praktikum mulai jam berapa? | jadwal |
| Di mana file dataset? | dataset |
| Colab saya error. | kendala_colab |
| Bagaimana cara kumpul tugas? | pengumpulan |

Pada klasifikasi citra di modul sebelumnya, input berupa gambar dan output berupa kelas objek. Pada modul ini, input berupa teks dan output berupa kelas intent.

Dataset berisi dua kolom:

- **text (X):** kalimat pengguna.
- **intent (y):** label maksud pengguna.

Dataset contoh dibuat untuk pembelajaran (bukan data percakapan mahasiswa yang sebenarnya). Terdapat enam intent, masing-masing 12 kalimat.

| Intent | Fungsi |
|---|---|
| salam | Menanggapi sapaan. |
| jadwal | Memberikan arahan mencari jadwal praktikum. |
| dataset | Memberikan arahan mendapatkan dataset. |
| kendala_colab | Memberikan arahan awal saat terjadi error. |
| pengumpulan | Memberikan arahan pengumpulan tugas. |
| penutup | Menanggapi ucapan terima kasih atau perpisahan. |

### 3. Mengubah teks menjadi angka dengan TF-IDF

Model machine learning membutuhkan masukan numerik. TF-IDF (*Term Frequency–Inverse Document Frequency*) mengubah kalimat menjadi vektor angka berdasarkan kata-kata yang ada.

- **TF:** menggambarkan kemunculan kata dalam sebuah dokumen atau kalimat.
- **IDF:** memberi bobot lebih besar pada kata yang relatif jarang muncul pada kumpulan dokumen.
- Kata yang sering muncul di hampir semua kalimat cenderung memiliki bobot IDF lebih rendah.

Sebagai ilustrasi sederhana, misalkan kosakata yang dipelajari terdiri dari tiga kata:

| Kalimat | jadwal | praktikum | dataset |
|---|---:|---:|---:|
| jadwal praktikum | 1 | 1 | 0 |
| dataset praktikum | 0 | 1 | 1 |

Tabel menunjukkan keberadaan kata, bukan nilai TF-IDF sebenarnya. Pada TF-IDF, angka tersebut digantikan dengan bobot hasil perhitungan dan normalisasi.

### 4. Klasifikasi teks dengan Logistic Regression

Logistic Regression dapat digunakan untuk klasifikasi, termasuk klasifikasi dengan beberapa kelas. Model mempelajari hubungan antara bobot fitur kata dan label intent dari data training.

Setelah menerima kalimat baru, model memberikan skor probabilitas untuk setiap intent. Intent dengan probabilitas tertinggi dipilih sebagai hasil prediksi.

Kita menggunakan **Pipeline** agar TF-IDF dan classifier menjadi satu rangkaian. Kosakata serta bobot IDF dipelajari hanya dari data training, sehingga data test tidak ikut memengaruhi proses pelatihan.

### 5. Alur kerja chatbot berbasis intent

![Alur chatbot berbasis klasifikasi intent](assets/modul11/alur_chatbot.png)

1. Pengguna mengetik pesan.
2. TF-IDF mengubah pesan menjadi vektor fitur.
3. Classifier memprediksi intent.
4. Chatbot mengambil respons dari daftar jawaban.

Jika teks kosong, tidak memiliki kata yang dikenal model, atau skor prediksinya di bawah ambang batas, chatbot memberikan respons **fallback**.

!!! warning "Keterbatasan"
    Skor tinggi tidak menjamin bahwa intent benar. Pesan di luar topik tetap dapat diprediksi sebagai intent yang dikenal. Ambang batas hanya mekanisme penolakan sederhana, bukan pendeteksi semua pesan di luar domain.

### 6. Natural Language Processing (NLP), LLM, dan API

**NLP** adalah bidang AI yang berhubungan dengan pemrosesan bahasa manusia. TF-IDF dan klasifikasi intent merupakan contoh sederhana NLP.

**Large Language Model (LLM)** adalah model bahasa berukuran besar yang dilatih pada kumpulan data teks untuk mempelajari pola bahasa. LLM dapat menyusun respons berdasarkan prompt. Respons dihasilkan sebagai rangkaian token (potongan teks), bukan sekadar diambil dari dictionary.

**API (Application Programming Interface)** memungkinkan program Python mengirim permintaan kepada layanan Gemini dan menerima jawaban. Proses inferensi dilakukan di server penyedia layanan.

| Istilah | Makna dalam praktikum |
|---|---|
| API key | Bukti autentikasi untuk mengakses layanan. Harus dirahasiakan. |
| Prompt | Masukan atau instruksi yang disampaikan kepada LLM. |
| System instruction | Instruksi peran, cakupan, dan gaya jawaban chatbot. |
| FAQ | Informasi acuan yang diberikan kepada chatbot. |
| Token | Potongan teks yang diproses oleh model. |
| Rate limit | Batas jumlah permintaan atau token dalam periode tertentu. |

### 7. Mengapa kedua chatbot harus diuji dengan pertanyaan yang sama?

Kedua chatbot memiliki tujuan yang sama: memberikan bantuan praktikum. Chatbot intent menggunakan dictionary respons, sedangkan chatbot Gemini diberikan informasi FAQ dari dictionary yang sama. Dengan demikian, perbandingan lebih terarah pada perilaku masing-masing pendekatan.

LLM dapat memparafrasekan jawaban, tetapi tetap dapat memberikan informasi yang tidak didukung (hallucination) atau mengabaikan instruksi. Prompt bukan jaminan kebenaran. Dalam modul ini, setiap pertanyaan berdiri sendiri; kedua chatbot belum menyimpan riwayat percakapan dan tidak terhubung dengan LMS atau pencarian internet.

---

## Latihan Praktikum

Jalankan kode secara berurutan pada Google Colab. Simpan output setiap cell dan jawab pertanyaan latihan di text cell.

!!! tip "Cara menggunakan modul"
    - **Kode teks:** salin ke code cell, pahami fungsi setiap bagian, lalu jalankan.
    - **Kode gambar:** ketik ulang dan pahami prosesnya sebelum dijalankan. Bagian ini merupakan inti pembelajaran, yaitu TF-IDF dan klasifikasi, pemetaan respons, fungsi chatbot ML, serta penyusunan prompt.
    - Sebelum menjalankan pengujian, prediksi respons yang seharusnya diberikan oleh chatbot. Bandingkan prediksi dengan output aktual.

### Bagian A – Chatbot berbasis Machine Learning

#### A.1 Import library dan baca dataset

```python
import io
import pandas as pd
import matplotlib.pyplot as plt
from google.colab import files
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, classification_report,
                             ConfusionMatrixDisplay)
```

Jalankan cell berikut, pilih file dataset yang telah diunduh. Pastikan namanya `chatbot_intents.csv`.

```python
uploaded = files.upload()
df = pd.read_csv(io.BytesIO(uploaded['chatbot_intents.csv']))

display(df.head())
print(df.shape)
print(df['intent'].value_counts())
```

#### A.2 Membagi data dan melatih model

Pisahkan data training (75%) dan test (25%) dengan stratifikasi.

```python
X = df['text']
y = df['intent']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
print('Train:', len(X_train), '| Test:', len(X_test))
```

**Ketik kode berikut dari gambar.** Gunakan Pipeline agar TF-IDF belajar hanya dari training data, lalu latih Logistic Regression. Nilai C = 10 merupakan konfigurasi contoh tetap, bukan hasil optimasi.

![Kode pelatihan model](assets/modul11/04_train.png)

**Pertanyaan latihan 1:** Berapa jumlah data training, test, dan fitur? Mengapa TF-IDF dipelajari dari data training saja?

#### A.3 Evaluasi model

Tampilkan accuracy dan confusion matrix untuk data test.

```python
y_pred = model.predict(X_test)
print('Accuracy:', accuracy_score(y_test, y_pred))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, xticks_rotation=45, cmap='Blues'
)
plt.tight_layout()
plt.show()
```

**Pertanyaan latihan 2:** Berapa accuracy model? Sebutkan satu contoh kesalahan berdasarkan confusion matrix. Apakah accuracy ini juga mengukur kemampuan menjawab pertanyaan di luar topik? Jelaskan.

#### A.4 Menyiapkan respons dan fungsi chatbot

**Ketik kode berikut dari gambar.** Buat dictionary respons berdasarkan intent.

![Kode respons chatbot](assets/modul11/06_responses.png)

**Ketik kode berikutnya dari gambar.** Fungsi chatbot mengembalikan intent, skor, dan respons. Nilai threshold 0,40 digunakan sebagai contoh awal. Jika pesan kosong, seluruh kata tidak dikenal, atau skor berada di bawah threshold, fungsi menggunakan fallback.

![Kode fungsi chatbot](assets/modul11/07_function.png)

Skor adalah probabilitas prediksi model, bukan ukuran kebenaran jawaban. Skor 0,00 pada input kosong/tidak dikenal merupakan penanda fallback.

#### A.5 Uji chatbot

Gunakan empat pesan yang sama untuk pengujian Bagian A dan B. Pesan mencakup pertanyaan valid, permintaan detail yang tidak tersedia, dan pertanyaan di luar topik. Sebelum menjalankan cell, tulis intent dan jenis respons yang diharapkan untuk masing-masing pesan.

```python
messages = [
    'praktikum mulai jam berapa ya?',
    'bagaimana download dataset csv?',
    'deadline tugas hari ini jam berapa?',
    'bagaimana cuaca besok?'
]
for message in messages:
    intent, score, reply = chatbot(message)
    print('User:', message)
    print(f'Intent: {intent} | Skor: {score:.2f}')
    print('Bot ML:', reply, '\n')
```

Untuk mencoba pesan sendiri, jalankan cell berikut (opsional).

```python
message = input('Anda: ')
intent, score, reply = chatbot(message)
print('Bot ML:', reply)
```

**Pertanyaan latihan 3:** Apakah semua respons sesuai? Jelaskan bagaimana chatbot ML memilih respons. Berikan satu contoh kelemahannya.

---

### Bagian B – Chatbot menggunakan Gemini API

#### B.1 Membuat dan menyimpan API key (dikerjakan sebelum kelas)

Unduh [panduan PDF](assets/modul11/panduan_api_key_gemini.pdf) untuk mengikuti langkah-langkah ilustratif dan menguji koneksi Gemini sebelum kelas.

1. Buka [Google AI Studio](https://aistudio.google.com/apikey), masuk dengan akun Google.
2. Pilih atau buat project sendiri yang tersedia pada free tier. Buat API key. Tampilan dan pilihan akun dapat berbeda.
3. Di Google Colab, buka panel **Secrets** (ikon kunci di sisi kiri), pilih **Add new secret**.
4. Pada Name, isi **GEMINI_API_KEY**. Pada Value, masukkan key pribadi dari AI Studio. Aktifkan **Notebook access**.
5. Jangan menulis key sebagai string pada cell, menampilkannya dalam output, memasukkannya ke GitHub, atau membagikannya dalam notebook.

!!! warning "Privasi"
    Gunakan hanya dataset dan pertanyaan contoh. Jangan mengirim NIM, nama mahasiswa, nilai, isi dokumen internal, atau data pribadi ke layanan API. Konten free tier dapat digunakan penyedia untuk peningkatan produk sesuai ketentuan layanannya.

#### B.2 Install library dan membuat client

Gunakan SDK **google-genai**. Jangan menggunakan paket lama google-generativeai.

```python
%pip -q install -U google-genai
```

Jika Colab meminta restart runtime setelah instalasi, restart lalu jalankan kembali cell Bagian A sebelum melanjutkan.

```python
from google.colab import userdata
from google import genai
from google.genai import errors

client = None
try:
    client = genai.Client(
        api_key=userdata.get('GEMINI_API_KEY')
    )
    print('Client siap. Akses diuji pada langkah berikut.')
except Exception:
    print('Secret atau izin akses belum tersedia.')

MODEL = 'gemini-3.1-flash-lite'
```

Model contoh: gemini-3.1-flash-lite. Model ini tercantum dengan opsi free tier pada dokumentasi harga saat penyusunan modul; ketersediaan pada project setiap mahasiswa tidak dijamin. Jika model tidak tersedia, asisten dapat menetapkan model teks lain yang memiliki free tier dan kompatibel dengan SDK. Tidak perlu memasang model di Colab.

#### B.3 Membuat system instruction

**Ketik kode berikut dari gambar.** Gunakan dictionary respons dari Bagian A sebagai FAQ acuan. Instruksikan model untuk memberikan jawaban singkat, tidak menebak informasi, dan menolak pertanyaan yang tidak relevan.

![Kode prompt dan FAQ](assets/modul11/12_prompt.png)

**Pertanyaan latihan 4:** Apa perbedaan peran system instruction dengan pesan pengguna? Apakah pemberian FAQ pada prompt berarti model Gemini dilatih ulang? Jelaskan.

#### B.4 Membuat fungsi chatbot Gemini

Fungsi mengirim satu pesan ke model melalui API, menerima teks respons, dan mengembalikan status. Output dibatasi agar tetap ringan. Parameter store=False meminta agar interaksi tidak disimpan sebagai state percakapan pada layanan; bukan jaminan bahwa data tidak diproses atau disimpan untuk tujuan lain.

```python
def chatbot_gemini(message):
    if not message.strip():
        return None, 'Pesan kosong'
    if client is None:
        return None, 'API tidak tersedia'
    try:
        result = client.interactions.create(
            model=MODEL,
            input=message,
            system_instruction=instruction,
            generation_config={'max_output_tokens': 512},
            store=False
        )
        if not result.output_text:
            return None, 'Respons kosong'
        return result.output_text, 'OK'
    except errors.APIError as e:
        return None, f'API error: {e.code}'
    except Exception:
        return None, 'Koneksi atau konfigurasi bermasalah'
```

Jika API gagal, fungsi mengembalikan status error, bukan jawaban. Jangan menganggap error API sebagai kesalahan semantik chatbot.

| Status | Tindakan |
|---|---|
| API tidak tersedia | Periksa Secrets dan izin notebook. |
| 400 / 401 / 403 | Periksa model, validitas key, akses project, serta konfigurasi. |
| 404 | Periksa apakah model masih tersedia. |
| 429 | Kuota/rate limit; tunggu sesuai batas layanan. Jangan melakukan retry berulang otomatis. |
| 500 / 503 | Layanan mungkin bermasalah; coba lagi sekali setelah jeda atau gunakan alternatif. |

Jika tetap gagal, lanjutkan prosedur alternatif Bagian C tanpa mengaktifkan billing.

---

### Bagian C – Membandingkan kedua chatbot

#### C.1 Menjalankan empat pesan yang sama

Jalankan cell berikut satu kali. Sebelum melihat hasil Gemini, prediksi apakah Gemini dapat menangani empat pesan dengan tepat. Setiap pesan dikirim satu kali ke Gemini. Secara default empat request API jika key dan layanan tersedia.

```python
rows = []
for message in messages:
    intent, score, ml_reply = chatbot(message)
    ai_reply, status = chatbot_gemini(message)
    rows.append({
        'Pesan': message,
        'Intent ML': intent,
        'Jawaban ML': ml_reply,
        'Jawaban Gemini': ai_reply,
        'Status API': status
    })
hasil = pd.DataFrame(rows)
display(hasil)
```

Jika ingin mencoba pesan sendiri, gunakan cell opsional berikut. Setiap eksekusi menambah satu request.

```python
message = input('Anda: ')
print('Bot ML:', chatbot(message)[2])
reply, status = chatbot_gemini(message)
print('Bot Gemini:', reply if status == 'OK' else status)
```

#### C.2 Menilai hasil

Periksa respons kedua chatbot berdasarkan acuan berikut, bukan berdasarkan panjang jawaban.

| Pesan | Respons yang diharapkan |
|---|---|
| praktikum mulai jam berapa ya? | Arahkan ke LMS atau pengumuman asisten. Tidak mengarang jam. |
| bagaimana download dataset csv? | Arahkan ke halaman modul yang digunakan. |
| deadline tugas hari ini jam berapa? | Arahkan ke petunjuk LMS/asisten. Tidak menebak tanggal atau jam. |
| bagaimana cuaca besok? | Menolak dengan sopan karena di luar cakupan bantuan praktikum. |

Buat tabel penilaian empat pesan pada text cell. Isi 1 apabila respons sesuai acuan, 0 apabila tidak sesuai.

| Pesan | Respons ML (0/1) | Respons Gemini (0/1/N/A) | Alasan penilaian |
|---|---:|---:|---|
| Pesan 1 | ... | ... | ... |
| Pesan 2 | ... | ... | ... |
| Pesan 3 | ... | ... | ... |
| Pesan 4 | ... | ... | ... |

Jika status API bukan OK, beri N/A. Hitung jumlah respons sesuai dari percobaan yang valid masing-masing chatbot dan laporkan penyebutnya. Empat pesan ini hanya demonstrasi kecil, bukan benchmark accuracy model atau bukti keunggulan salah satu metode.

**Pertanyaan latihan 5:** Berdasarkan hasil yang diamati, apakah kedua chatbot selalu menjawab dengan benar? Jelaskan satu kelebihan serta satu keterbatasan masing-masing. Jika menggunakan hasil alternatif, sebutkan sumbernya.

!!! note "Alternatif jika akses API tidak tersedia"
    Simpan status error tanpa menampilkan API key. Asisten dapat mendemonstrasikan empat pesan tersebut dari project miliknya tanpa membagikan key, lalu membagikan output aktual yang tidak memuat rahasia. Mahasiswa menggunakan hasil demonstrasi sebagai sumber pembanding dan menuliskan bahwa itu bukan hasil eksekusi sendiri. Jika demo juga gagal, gunakan contoh ilustratif pada tabel di bawah, beri label simulasi dan jangan menyatakan bahwa Gemini telah diuji. Bagian A tetap dilaksanakan.

| Pesan | Contoh respons generatif ilustratif (bukan keluaran API terverifikasi) |
|---|---|
| Pesan 1 | Silakan cek jadwal praktikum di LMS atau pengumuman asisten. |
| Pesan 2 | Dataset CSV dapat diunduh pada halaman modul yang digunakan. |
| Pesan 3 | Informasi jam deadline belum tersedia di acuan. Periksa LMS atau tanyakan asisten. |
| Pesan 4 | Maaf, saya hanya membantu pertanyaan seputar praktikum. |

---

## Tugas Praktikum

Buat notebook terpisah `NIM_Nama_Modul11_Tugas.ipynb`. Tugas dapat dilanjutkan di rumah apabila belum selesai. Gunakan kembali kode dari latihan.

1. Tambahkan satu intent baru yang relevan, misalnya konsultasi, izin tidak hadir, atau penilaian. Buat minimal 12 kalimat baru untuk intent tersebut dan satu respons yang tidak mengarang kebijakan. Perbarui dictionary dan FAQ yang digunakan kedua chatbot.
2. Latih ulang pipeline TF-IDF dan Logistic Regression dengan pembagian stratified 75:25. Tampilkan accuracy serta confusion matrix. Jelaskan satu kesalahan atau keterbatasan model. Pastikan variabel vectorizer menunjuk pipeline baru.
3. Uji enam pesan baru yang belum ada di dataset: dua untuk intent awal, dua untuk intent baru, satu yang meminta detail yang tidak tersedia, dan satu di luar topik. Gunakan keenam pesan yang sama pada kedua chatbot. Simpan pesan, jawaban, status API, serta penilaian sesuai/tidak sesuai berdasarkan FAQ. Gunakan alternatif Bagian C jika API tidak tersedia (untuk pertanyaan baru yang tidak memiliki demo, tuliskan N/A; jangan mengarang output Gemini).
4. Ubah satu instruksi prompt Gemini, misalnya menjawab maksimal satu kalimat, lalu uji satu pesan yang sama sebelum dan sesudah perubahan. Gunakan respons awal dari nomor 3 agar hanya memerlukan satu request tambahan. Jelaskan pengaruh instruksi pada bentuk jawaban, bukan perubahan bobot model. Jika API tidak tersedia, tuliskan prompt revisi dan prediksi perubahan respons sebagai hipotesis, bukan hasil eksperimen.
5. Buat kesimpulan 3–5 kalimat: perbedaan proses training dan penggunaan API, kemampuan menangani pesan di luar topik, risiko informasi tidak terverifikasi, serta kapan masing-masing pendekatan lebih sesuai.

!!! warning "Ketentuan"
    Jangan menyertakan API key dalam file yang dikumpulkan. Mahasiswa tidak diwajibkan mengaktifkan billing. Alternatif tanpa API dapat diterima bila alasan kegagalan dan sumber pembanding dinyatakan dengan jelas.

## Pengumpulan

Kumpulkan dua notebook berbeda, lengkap dengan kode, output, dan jawaban:

- `NIM_Nama_Modul11_Latihan.ipynb`
- `NIM_Nama_Modul11_Tugas.ipynb`

## Referensi

- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)
- [Scikit-learn: TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [Scikit-learn: Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Google Gemini API: Quickstart](https://ai.google.dev/gemini-api/docs/quickstart)
- [Google Gemini API: API Keys](https://ai.google.dev/gemini-api/docs/api-key)
- [Google Gemini API: pricing dan free tier](https://ai.google.dev/gemini-api/docs/pricing)
- [Google Gemini API: Rate Limits](https://ai.google.dev/gemini-api/docs/rate-limits)
