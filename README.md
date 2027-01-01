# Nağme

Nağme sıfırdan, yapay sesle eğitilmiş küçük bir Türkçe metin okuma modelidir. Tek kadın sesi vardır, 24 kHz ses üretir ve ekran kartı istemez.

*Nağme is a small Turkish text-to-speech model (6.55M parameters, one synthetic female voice, 24 kHz) trained from scratch. It runs on CPU.*

| Özellik | Değer |
|---|---|
| Parametre | 6,55 milyon |
| Dosya boyutu | 26 MB |
| Ses | 24 kHz, tek kadın sesi (yapay, gerçek bir kişiye ait değil) |
| Eğitim verisi | 11,86 saat, 15.620 cümle |
| Hız | Tek işlemci çekirdeğinde gerçek zamanın yaklaşık 6 katı (kendi ölçümümüz) |

**[Tarayıcıda deneyin](https://ersinhf.github.io/nagme-tts/)** (ilk açılışta yaklaşık 29 MB indirir, yazdığınız metin cihazınızdan çıkmaz) · [Model (Hugging Face)](https://huggingface.co/ersinhf/nagme-turkish-tts)

## Çalıştırma
Bu depoyu indirin, sonra:

```bash
pip install -r requirements.txt
python egitim/seslendir.py --metin "Merhaba!" --cikti merhaba.wav
```

Model ilk çalıştırmada [Hugging Face](https://huggingface.co/ersinhf/nagme-turkish-tts)'ten iner (26 MB). Elinizdeki bir dosyayı kullanmak için `--model nagme-v1.0.pt` ekleyin.

## Klasörler
| Klasör | Ne yapar |
|---|---|
| `hizalama/` | Metin kuralları. Sesleri iki Türkçe harf modeliyle dinler, harf sürelerini çıkarır, eğitim cümlelerini seçer |
| `egitim/` | Veriyi hazırlar, modeli eğitir, ölçer, metin okutur |
| `sayfa/` | Tarayıcıda çalışan deneme sayfasının kaynağı |
| `docs/` | Aynı sayfanın yayındaki hâli (GitHub Pages). [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT) içerir |

Cümle seçme ve toplu ses üretme betikleri bu depoda yok, bu yüzden eğitim verisi buradaki kodla baştan üretilemez.

## Deneme sayfası
`python sayfa/aktar.py --model nagme-v1.0.pt --cikti onnx/ --yarim`, sonra `bash sayfa/kur_sayfa.sh onnx/ node_modules/onnxruntime-web yayin/` (yolları tam verin, onnxruntime-web 1.22.0).
Metin kuralları iki yerdedir: `hizalama/metin.py` ve `sayfa/dil.js`. Biri değişirse öteki de değişmeli, `sayfa/dil_sina.py` farkı yakalar.

## Metin kuralları
Sayı, tarih, saat, para, telefon, birim, oran, Roma rakamı, sık kısaltma ve internet adresleri okunmadan önce yazıya çevrilir:
`14.30` "on dört otuz", `3,30 TL/kWh` "kilovat saat başına üç lira otuz kuruş", `2. Dünya Savaşı` "ikinci Dünya Savaşı".

## Nasıl eğitildi?
- **Ses:** [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0) ile üretildi. Ses bir tariften tasarlandı, gerçek bir kişiden kopyalanmadı.
- **Cümleler:** [Common Voice](https://commonvoice.mozilla.org) Türkçe cümle listesi (CC0) ve kendi yazdığımız sayı, tarih, para şablonları.
- **Süzme:** Sesler Whisper ve iki Türkçe harf modeliyle denetlendi, uymayanlar atıldı.
- **Mimari:** Kod baştan yazıldı. Ana modelin üzerine küçük bir dalga ağı eklendi.

## Sınırlar
- Yalnızca Türkçe okur. Yabancı adlar yazıldığı gibi okunur ve sık yanılır.
- Seyrek sözcüklerde küçük harf kaymaları olur ("röportaj" gibi).
- Ses, eğitim kayıtlarından biraz daha düzgün ve mekaniktir.
- Tek ses vardır. Duygu ayarı yoktur.

## Kullanım
Ürettiğiniz sesin yapay olduğunu belirtin. Başkasını taklit etmek, dolandırıcılık ya da yanıltıcı içerik için kullanmayın.

## English
Nağme is a small Turkish text-to-speech model trained from scratch on synthetic speech.

- **Small:** 6.55M parameters, 26 MB. No GPU needed, and it also runs in the browser.
- **Voice:** one female voice at 24 kHz. The voice was designed from a text description, not cloned from a real person.
- **Training data:** 11.86 hours (15,620 sentences) generated with VoxCPM2 (Apache-2.0). Sentences come from the Turkish Common Voice sentence list (CC0) and our own templates.
- **Text front end:** numbers, dates, times, currency, phone numbers, units and common abbreviations are written out before reading.
- **Limits:** Turkish only, no emotion control. Foreign names are often mispronounced.

Please label generated audio as AI-generated, and do not use it for impersonation, fraud or misinformation.

## Lisans
Apache-2.0.
