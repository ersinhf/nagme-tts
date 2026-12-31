#!/bin/bash
# Colab'da dalga ağı eğitimi; süreç ölürse kaldığı yerden yeniden başlatır.
# Kullanım: bash calistir_dalga.sh <koşu adı> <temel koşu> [egit_dalga.py seçenekleri]
cd "$(dirname "$0")"; exec 9>/tmp/dalga.kilit; flock -n 9 || { echo "zaten çalışıyor"; exit 0; }
Y=/content/drive/MyDrive/turkce-tts/model; AD=$1; TEMEL=$2; shift 2; [ -f /content/oz/dizin.json ] || { echo "HATA: hazır veri yok"; exit 1; }
M=$(ls $Y/$TEMEL/model_*.pt 2>/dev/null | sort | tail -1); E=$(ls -t $Y/$TEMEL/son_?.pt 2>/dev/null | head -1); [ -n "$M" ] && [ -n "$E" ] || { echo "HATA: temel model yok"; exit 1; }
mkdir -p $Y/$AD; [ -f $Y/$AD/temel.txt ] || echo "$M $E" > $Y/$AD/temel.txt; read M E < $Y/$AD/temel.txt; echo "TEMEL $M"   # yeniden başlarsa aynı temelle sürer
for i in $(seq 5); do
  python egit_dalga.py --temel $M --elestirmen $E --veri /content/oz --cikti $Y/$AD "$@"; k=$?
  [ $k = 0 ] && { echo HEPSI_BITTI; exit 0; }
  echo "YENIDEN $i (çıkış $k)"; sleep 10
done; echo VAZGECILDI
