# Pengukuran tinggi badan dan kardus dengan kamera stereo

Saya merekam diri sambil memegang kardus dengan dua kamera lab. Pengukuran memakai OpenCV dan NumPy. [Video hasil lengkap, 26 detik](hasil/video/video_hasil_perhitungan_per_frame.mp4)

## Bukti pengerjaan

### 1. Kalibrasi

Saya memakai chessboard **8 × 6 sudut dalam** dengan sisi kotak **25 mm**. Dari 40 pasangan foto, 26 dipakai untuk kalibrasi dan 6 untuk pengujian. Resolusinya **640 × 480** per kamera.

- Galat reproyeksi kamera kiri **0,356 px**, kanan **0,394 px**, dan stereo **0,449 px**.
- Jarak antarkamera hasil kalibrasi **106,51 mm**.

[Foto asli](data/calib) · [Contoh deteksi sudut](hasil/bukti/foto_kalibrasi.jpg) · [Parameter YAML](hasil/kalibrasi/parameter_kalibrasi_stereo.yaml) · [Parameter NPZ](hasil/kalibrasi/kalibrasi.npz) · [Statistik](hasil/kalibrasi/kalibrasi.json)

### 2. Rectification

Saya sejajarkan gambar kiri dan kanan. Pada enam pasangan uji, rata-rata selisih baris titik yang sama turun dari **3,36 px ke 0,50 px**. [Bukti sebelum dan sesudah](hasil/kalibrasi/rectification.png)

### 3. Disparity dan jarak

Saya hitung selisih posisi titik kiri dan kanan, lalu ubah menjadi jarak dari kamera kiri. Contoh berikut memakai jarak antarlensa yang saya ukur, **100 mm**.

| Titik | Frame | Disparity | Jarak |
| --- | ---: | ---: | ---: |
| Kerah baju | 396 | 19,90 px | 264,75 cm |
| Sudut kardus | 474 | 56,70 px | 92,92 cm |

[Peta disparity dan rumus](hasil/bukti/disparity_dan_jarak.jpg) · [CSV perhitungan](hasil/bukti/contoh_disparity_dan_jarak.csv)

### 4. Pengukuran

Saya ukur kepala sampai tumit dan tiga rusuk kardus. Hasil akhir tinggi badan **167,51 cm**. Ukuran kardus **19,94 × 22,22 × 12,03 cm** (panjang × lebar × tinggi).

Rekaman berisi **650 pasangan frame**. Urutan input yang cocok dengan kalibrasi adalah `right_01.mp4` untuk kiri dan `left_01.mp4` untuk kanan. Tanda `--` di video berarti titik ukur belum bisa dicocokkan pada frame itu.

[Rekaman kiri](data/video/right_01.mp4) · [Rekaman kanan](data/video/left_01.mp4) · [Cuplikan badan](hasil/bukti/pengukuran_subjek.jpg) · [Cuplikan kardus](hasil/bukti/pengukuran_objek.jpg) · [CSV 650 frame](hasil/bukti/perhitungan_video_per_frame.csv)

### 5. Evaluasi

Saya bandingkan hasil program dengan ukuran manual.

| Ukuran | Manual | Hasil awal | Hasil akhir | Galat akhir |
| --- | ---: | ---: | ---: | ---: |
| Tinggi badan | 164,00 cm | 180,03 cm | 167,51 cm | 2,14% |
| Panjang kardus | 21,00 cm | 19,84 cm | 19,94 cm | 5,05% |
| Lebar kardus | 21,50 cm | 22,48 cm | 22,22 cm | 3,37% |
| Tinggi kardus | 12,00 cm | 13,01 cm | 12,03 cm | 0,25% |

Pada rekaman ini, rata-rata galat turun dari **7,08% ke 2,70%** setelah memakai skala 100 mm, arah tegak dari kusen untuk badan, dan empat frame acuan untuk kardus. [Evaluasi badan](hasil/video/perbaikan/subjek/evaluasi.md) · [Evaluasi kardus](hasil/video/perbaikan/objek/evaluasi.md)

## Cara menjalankan program

Jalankan dari folder proyek dengan Python 3.9 atau lebih baru. Untuk merekam dan menandai titik, gunakan terminal di desktop Linux.

```bash
python3 -m pip install -r requirements.txt
python3 calibrate_stereo.py --cols 8 --rows 6 --square-mm 25
```

<details>
<summary>Mengulang pengukuran dari video yang sudah ada</summary>

Perintah ini menggunakan penanda yang sudah disimpan. Hasil akhir ditulis ke folder `hasil/video/perbaikan/`.

```bash
python3 measure_video.py --left data/video/right_01.mp4 --right data/video/left_01.mp4 \
  --annotations hasil/video/subjek/titik.json --frames 16 --baseline-mm 100 \
  --vertical-lines hasil/video/perbaikan/garis_vertikal.json --actual-height-cm 164 \
  --output hasil/video/perbaikan/subjek

python3 measure_video.py --left data/video/right_01.mp4 --right data/video/left_01.mp4 \
  --annotations hasil/video/objek/titik.json --frames 17 --baseline-mm 100 --fit-box \
  --actual-length-cm 21 --actual-width-cm 21.5 --actual-object-height-cm 12 \
  --output hasil/video/perbaikan/objek
```

[Program kalibrasi](calibrate_stereo.py) · [Program pengukuran video](measure_video.py)

</details>

<details>
<summary>Merekam video baru atau mencoba mode live</summary>

Untuk merekam, jalankan perintah berikut. Tekan **S** untuk menyimpan pasangan foto kalibrasi, **R** untuk mulai atau berhenti merekam, lalu **Q** untuk keluar.

```bash
python3 cap_stereo.py --left-id 6 --right-id 4
```

Untuk mencoba pengukuran langsung dengan kamera yang sama, jalankan perintah ini.

```bash
python3 live_measure.py --left-id 6 --right-id 4
```

Tekan **M**, lalu klik titik fisik yang sama di panel kiri dan kanan sesuai petunjuk. Tekan **Z** untuk memperbesar area di sekitar kursor atau **S** untuk melewati rusuk yang tertutup. Setelah menekan **Enter**, tarik kotak mengelilingi badan di gambar kiri dan tekan **Enter** lagi. Jika gambar buram, tekan **F** untuk menyalakan autofokus dan **L** untuk mematikannya setelah gambar tajam. Kalibrasi ulang jika pasangan kamera, posisi antarkamera, atau fokus lensanya berubah.

</details>
