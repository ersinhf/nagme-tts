#!/bin/bash
# Colab'da eğitim: veriyi hazırlar, eğitir; süreç ölürse kaldığı yerden yeniden başlatır.
# Kullanım: bash calistir.sh <koşu adı> [egit.py seçenekleri]
cd "$(dirname "$0")"; exec 9>/tmp/egitim.kilit; flock -n 9 || { echo "zaten çalışıyor"; exit 0; }
Y=/content/drive/MyDrive/turkce-tts; AD=$1; shift; [ -f $Y/hizalama/egitim.jsonl ] || { echo "HATA: Drive bağlı değil"; exit 1; }
pip install -q librosa soundfile scipy || { echo "HATA: kurulum"; exit 1; }
OMP_NUM_THREADS=1 python hazirla.py --ses $Y/uretim --liste $Y/hizalama/egitim.jsonl --cikti /content/oz || { echo "HATA: veri hazırlığı"; exit 1; }
mkdir -p $Y/model/$AD
for i in $(seq 8); do
  python egit.py --veri /content/oz --cikti $Y/model/$AD "$@"; k=$?
  [ $k = 0 ] && { echo HEPSI_BITTI; exit 0; }
  echo "YENIDEN $i (çıkış $k)"; sleep 10
done; echo VAZGECILDI
