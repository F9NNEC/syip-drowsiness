# Sistem Pemantauan Keselamatan Pengendara Mobil

Repositori ini berisi kode sumber dan dokumentasi pengembangan sistem pemantauan keselamatan pengendara berbasis integrasi kamera dasbor, ESP32, GPS, dan gelang pintar. Sistem menggabungkan visi komputer (*computer vision*), komunikasi IoT, serta dashboard web untuk memantau kondisi pengemudi secara *real-time*.

Proyek ini dikembangkan dalam rangka penelitian inovasi pada **Sriwijaya Young Innovators Program (SYIP) 2026 - Universitas Sriwijaya**.

---

## Gambaran Sistem

Sistem menggunakan kamera laptop/kamera USB untuk mendeteksi ekspresi mata dan mulut, posisi kepala, serta tingkat kantuk pengemudi. Hasil deteksi ditampilkan melalui dashboard Flask dan dikirim ke ESP32 untuk mengaktifkan alarm. ESP32 juga menerima data detak jantung, SpO2, status pause, dan permintaan kalibrasi dari perangkat wearable melalui ESP-NOW, kemudian mengirimkan data dan koordinat GPS ke aplikasi Python melalui serial.

---

## Fitur Utama

- **Deteksi kantuk pengemudi secara *real-time*** menggunakan MediaPipe Face Mesh.
- **Ekstraksi fitur wajah** berupa EAR (*Eye Aspect Ratio*), MAR (*Mouth Aspect Ratio*), PUC (*Pupil Circularity*), dan MOE (*Mouth-to-Eye Ratio*).
- **Deteksi posisi kepala** untuk mendeteksi pandangan menunduk, menoleh, atau kepala miring.
- **Kalibrasi wajah dan posisi kepala** saat pertama kali dijalankan serta kalibrasi ulang melalui dashboard.
- **Model LSTM PyTorch** untuk mengklasifikasikan status kantuk berdasarkan rangkaian fitur wajah.
- **Integrasi gelang pintar** melalui ESP-NOW untuk data BPM dan SpO2.
- **Kontrol perangkat** berupa pause/start, kalibrasi, alarm, dan restart ESP32 dari dashboard atau gelang.
- **Pelacakan GPS** melalui TinyGPSPlus dan modul GPS pada ESP32.
- **Dashboard web Flask** dengan autentikasi login, video MJPEG, data BPM, status deteksi, peta lokasi, dan kontrol ESP32.
- **Peringatan Telegram** untuk status kantuk dan kondisi berbahaya, termasuk koordinat GPS apabila tersedia.

Status deteksi yang digunakan oleh sistem:

| Status | Keterangan |
|---|---|
| `normal` | Pengemudi terdeteksi dalam kondisi normal |
| `drowsy` | Model mendeteksi indikasi kantuk |
| `danger` | Indikasi kantuk disertai kepala menunduk |

---

## Arsitektur Sistem

```text
Kamera Dasbor
     |
     | Video
     v
Python + OpenCV + MediaPipe
     |
     +--> Model LSTM PyTorch
     +--> Dashboard Flask/MJPEG
     +--> Peringatan Telegram
     |
     | Serial UART / COM port
     v
ESP32
  |      |
  |      +--> GPS
  |      +--> Buzzer
  |
  +--> ESP-NOW
           |
           v
      Gelang Pintar
      (BPM, SpO2, Pause, Calibrate)
```

---

## Teknologi yang Digunakan

### Komputer Vision dan AI
- Python
- OpenCV
- MediaPipe Face Mesh
- NumPy
- PyTorch
- Model LSTM dalam format TorchScript (`models/clf_lstm_jit6.pth`)

### Dashboard dan Backend
- Flask
- Werkzeug
- Python dotenv
- Leaflet untuk tampilan peta
- Server streaming MJPEG

### IoT dan Hardware
- ESP32
- ESP-NOW
- Serial UART
- Modul GPS dan TinyGPSPlus
- Buzzer
- Gelang pintar sebagai perangkat pengirim data BPM, SpO2, pause, dan permintaan kalibrasi
- Telegram Bot API

---

## Struktur Proyek

```text
.
├── dashboard.py         # Server Flask, autentikasi, dashboard, dan endpoint data
├── inference.py         # Kalibrasi, deteksi wajah, inferensi model, dan streaming video
├── microcontroller.py   # Koneksi ESP32, serial, GPS, dan data vital
├── celeris_bot.py       # Pengiriman notifikasi dan lokasi melalui Telegram
├── esp32/
│   └── esp/
│       └── esp.ino      # Firmware ESP32 GPS, ESP-NOW, serial, dan buzzer
├── models/
│   └── clf_lstm_jit6.pth
├── LICENSE
└── README.md
```

---

## Instalasi

### 1. Persyaratan

- Windows atau Linux
- Python 3.10 atau versi yang kompatibel dengan paket MediaPipe dan PyTorch
- Kamera USB atau kamera bawaan
- ESP32 dengan Arduino IDE
- Modul GPS yang mendukung format NMEA
- Port serial ESP32

### 2. Clone Repository

```bash
git clone https://github.com/F9NNEC/testDrow.git
cd testDrow
```

### 3. Buat dan Aktifkan Lingkungan Virtual

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Instal Dependensi Python

```bash
pip install flask werkzeug python-dotenv opencv-python mediapipe numpy torch pyserial
```

---

## Konfigurasi Lingkungan

Buat file `.env` pada direktori utama proyek. Jangan menaruh token atau password pada source code.

```env
DASHBOARD_USERNAME=admin
DASHBOARD_PASSWORD=ubah_password_anda
DASHBOARD_SECRET_KEY=ubah_dengan_kunci_rahasia_acak

TELEGRAM_BOT_TOKEN=token_bot_telegram
TELEGRAM_CHAT_ID=id_chat_telegram
```

Atur port ESP32 pada [dashboard.py](/E:/aditt/PythonProject/drowsiness/dashboard.py) dan [microcontroller.py](/E:/aditt/PythonProject/drowsiness/microcontroller.py):

```python
init_esp32(port='COM3')
```

Ganti `COM3` sesuai port ESP32 yang terdeteksi. Pada Linux, port dapat berupa `/dev/ttyUSB0` atau `/dev/ttyACM0`.

---

## Pemrograman dan Sambungan ESP32

1. Buka `esp32/esp/esp.ino` menggunakan Arduino IDE.
2. Instal library Arduino:
   - `TinyGPSPlus`
3. Konfigurasikan ESP32 board dalam Arduino IDE.
4. Sambungkan GPS ke ESP32:
   - RX GPS ke GPIO 16
   - TX GPS ke GPIO 17
   - Hubungkan VCC dan GND sesuai spesifikasi modul
5. Sambungkan buzzer ke GPIO 23 dan GND.
6. Upload firmware ke ESP32.
7. Sambungkan ESP32 ke komputer menggunakan kabel data USB.
8. Pastikan gateway ESP-NOW menerima data dari perangkat gelang dan ukuran struktur `SendData` tetap sesuai.

Baud rate komunikasi serial yang digunakan adalah **115200**.

---

## Menjalankan Sistem

1. Hubungkan ESP32 dan pastikan port serial tersedia.
2. Aktifkan kamera yang akan digunakan sebagai kamera dasbor.
3. Jalankan dashboard:

```bash
python dashboard.py
```

4. Buka dashboard melalui browser:

```text
http://127.0.0.1:5000
```

Pada penggunaan jaringan lokal, gunakan alamat IP komputer yang menjalankan server, misalnya:

```text
http://192.168.1.10:5000
```

Saat aplikasi mulai dijalankan, sistem membuka kamera, melakukan kalibrasi 75 frame, lalu memulai deteksi dan streaming video. Selama kalibrasi, pengemudi perlu menghadap lurus ke kamera.

---

## Kontrol Dashboard

Dashboard menyediakan:

- Login untuk membatasi akses.
- Tampilan video dari kamera dasbor.
- Status deteksi kantuk.
- Data detak jantung dan SpO2 dari gelang.
- Lokasi GPS pada peta.
- Kalibrasi ulang wajah.
- Restart ESP32.
- Perubahan status pause/start dari perangkat wearable.

---

## Notifikasi Telegram

Notifikasi dikirim otomatis ketika status berubah menjadi `drowsy` atau `danger`. Pesan dapat berisi waktu deteksi dan tautan lokasi Google Maps. Pengiriman dibatasi dengan jeda minimum lima detik untuk menghindari spam. Sistem tetap dapat berjalan jika variabel Telegram belum dikonfigurasi, tetapi notifikasi tidak akan dikirim.

---

## Tim Pengembang

**Sriwijaya Young Innovators Program (SYIP) 2026 - Universitas Sriwijaya**

- Melvin Jones Lamhot Sinaga
- Aditya Tri Andriyansyah
- M. Nur Romadhon
- Syifa Azzahrah
- Ardi Bagus Wiranata

---

## Kredit dan Atribusi Open Source

Pengembangan modul deteksi kantuk mengadaptasi dan memodifikasi kode sumber terbuka:

- **Drowsiness-Detection-Mediapipe** oleh **Samradh Agarwal** dan **Abhishek Tandon**
- Repositori: https://github.com/Tandon-A/Drowsiness-Detection-Mediapipe
- Lisensi: MIT License

Komponen lain yang digunakan antara lain MediaPipe, OpenCV, PyTorch, Flask, Leaflet, TinyGPSPlus, dan Telegram Bot API.

---

## Lisensi

Hak Cipta © 2026 Tim Sriwijaya Young Innovators Program (SYIP) 2026 - Universitas Sriwijaya.

Kode sumber proyek ini dilisensikan di bawah **MIT License**. Silakan lihat file [LICENSE](/E:/aditt/PythonProject/drowsiness/LICENSE) untuk informasi selengkapnya.
