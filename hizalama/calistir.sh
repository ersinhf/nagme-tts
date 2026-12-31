#!/bin/bash
# Colab'da ikinci kalite kontrolü: dinle, hizala, seç. Yarıda kalırsa yeniden çalıştırmak yeter.
cd "$(dirname "$0")"; exec 9>kilit; flock -n 9 || { echo "zaten çalışıyor"; exit 0; }
Y=/content/drive/MyDrive/turkce-tts; [ -f $Y/uretim/sonuc.jsonl ] || { echo "HATA: Drive bağlı değil"; exit 1; }
pip install -q transformers soundfile scipy; export OMP_NUM_THREADS=1
for i in 1 2 3; do python calistir.py --kaynak $Y/uretim --cikti $Y/hizalama && { python sec.py --kaynak $Y/uretim --hiza $Y/hizalama --cikti $Y/hizalama/egitim.jsonl && echo HEPSI_BITTI; exit; }; echo "YENIDEN $i"; sleep 5; done; echo VAZGECILDI
