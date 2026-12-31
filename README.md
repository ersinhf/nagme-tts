# Nağme

Nağme sıfırdan, yapay sesle eğitilmiş küçük bir Türkçe metin okuma modelidir. Tek kadın sesi vardır, 24 kHz ses üretir ve ekran kartı istemez.

*Nağme is a small Turkish text-to-speech model (6.55M parameters, one synthetic female voice, 24 kHz) trained from scratch. It runs on CPU.*

| | |
|---|---|
| Parametre | 6,55 milyon |
| Dosya boyutu | 26 MB |
| Ses | 24 kHz, tek kadın sesi (yapay, gerçek bir kişiye ait değil) |
| Eğitim verisi | 11,86 saat, 15.620 cümle |
| Hız | Tek işlemci çekirdeğinde gerçek zamanın yaklaşık 6 katı (kendi ölçümümüz) |

**[Tarayıcıda deneyin](https://ersinhf.github.io/nagme-tts/)** (ilk açılışta yaklaşık 29 MB indirir, yazdığınız metin cihazınızdan çıkmaz) · [Model (Hugging Face)](https://huggingface.co/ersinhf/nagme-tts)

## Çalıştırma
Model dosyası Hugging Face'te: [ersinhf/nagme-tts](https://huggingface.co/ersinhf/nagme-tts). [`nagme-v1.1.pt`](https://huggingface.co/ersinhf/nagme-tts/resolve/main/nagme-v1.1.pt) dosyasını indirip bu klasöre koyun, sonra:

```bash
pip install -r requirements.txt
python egitim/seslendir.py --model nagme-v1.1.pt --metin "Merhaba!" --cikti merhaba.wav
```

## Klasörler
| Klasör | Ne yapar |
|---|---|
| `hizalama/` | Metin kuralları. Sesleri iki Türkçe harf modeliyle dinler, harf sürelerini çıkarır, eğitim cümlelerini seçer |
| `egitim/` | Veriyi hazırlar, modeli eğitir, ölçer, metin okutur |
| `sayfa/` | Tarayıcıda çalışan deneme sayfasının kaynağı |
| `docs/` | Aynı sayfanın yayındaki hâli (GitHub Pages). [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT) içerir |

Cümle seçme ve toplu ses üretme betikleri bu depoda yok, bu yüzden eğitim verisi buradaki kodla baştan üretilemez.

## Deneme sayfası
`python sayfa/aktar.py --model nagme-v1.1.pt --cikti onnx/ --yarim`, sonra `bash sayfa/kur_sayfa.sh onnx/ node_modules/onnxruntime-web yayin/` (yolları tam verin, onnxruntime-web 1.22.0).
Metin kuralları iki yerdedir: `hizalama/metin.py` ve `sayfa/dil.js`. Biri değişirse öteki de değişmeli, `sayfa/dil_sina.py` farkı yakalar.

## Metin kuralları
Sayı, tarih, saat, para, telefon, birim, oran, Roma rakamı, sık kısaltma ve internet adresleri okunmadan önce yazıya çevrilir:
`14.30` "on dört otuz", `3,30 TL/kWh` "kilovat saat başına üç lira otuz kuruş", `2. Dünya Savaşı` "ikinci Dünya Savaşı".

## Nasıl eğitildi?
- **Ses:** [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0) ile üretildi. Ses bir tariften tasarlandı, gerçek bir kişiden kopyalanmadı.
- **Cümleler:** [Common Voice](https://commonvoice.mozilla.org) Türkçe cümle listesi (CC0) ve kendi yazdığımız sayı, tarih, para şablonları.
- **Süzme:** Sesler Whisper ve iki Türkçe harf modeliyle denetlendi, uymayanlar atıldı.
- **Mimari:** Fikir [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0), FastSpeech 2 ve DDSP'den. Kod baştan yazıldı. Üzerine küçük bir dalga ağı eklendi.

## Ölçümler
[Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard)'un Türkçe setleri, aynı tanıma modeli ve puanlama koduyla **kendimiz** ölçtük. Resmî sonuç değildir.

| Set | Kelime hatası (WER) |
|---|---|
| MiniMax | %2,67 |
| ZTTS2-Mini-clean | %6,57 |
| Ortalama | %4,62 |

İkinci sette, test cümlelerinde gördüğümüz iki okuma hatası (`ABD`, `2. Dünya Savaşı`) düzeltildikten sonra beş cümle yeniden ölçüldü. Düzeltmeden önceki ortalama %4,70'ti.
Bu sayılar anlaşılırlığı ölçer, doğallığı değil.

## Sınırlar
- Yalnızca Türkçe okur. Yabancı adlar yazıldığı gibi okunur ve sık yanılır.
- Seyrek sözcüklerde küçük harf kaymaları olur ("röportaj" gibi).
- Ses, eğitim kayıtlarından biraz daha düzgün ve mekaniktir.
- Tek ses vardır. Duygu ayarı yoktur.

## Kullanım
Ürettiğiniz sesin yapay olduğunu belirtin. Başkasını taklit etmek, dolandırıcılık ya da yanıltıcı içerik için kullanmayın.

## Lisans
Apache-2.0.
