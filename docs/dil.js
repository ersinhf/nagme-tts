// Türkçe yazı -> modelin okuduğu simgeler. hizalama/metin.py, sesler.py ve egitim/yazi.py ile aynı kurallar (dil_sina.py karşılaştırır).
const BIRLER = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"], ONLAR = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"];
const AYLAR = ["", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"];
const KISALTMA = { "Dr.": "Doktor", "Prof.": "Profesör", "Doç.": "Doçent", "Av.": "Avukat", "vb.": "ve benzeri", "vs.": "vesaire", "Sn.": "Sayın", "Cad.": "Caddesi", "Sok.": "Sokağı", "Mah.": "Mahallesi" };
const HARFLI = new Set("ABD AB BAE AKP AVM ATM AKM AŞ AYM AİHM AA DHA İBB İETT İDO EKG EEG DNA RNA HIV USB IMF ÖTV ÖSYM ÖSS AYT OECD GSYİH UTC GSMH EPDK".split(" ")), SIRA_ARD = "Soka[kğ]|Cadde|Lig|Ordu|Kolordu|Filo|Sınıf|Kat|Etap|Tur|Gün|Hafta|Dönem|Madde|Meşrutiyet|Köprü|Uluslararası|Ulusal|Geleneksel|Olağan|Abdülhamid|Bayezid|Beyazıt|Ramses|Elizabeth|Wilhelm|Nikolay|Katerina|Louis|Henry|Alparslan|Kılıç|Murat|Mehmet|Mustafa|Ahmet|Selim|Osman|Karl|Charles|Bölüm|Cilt|Kısım|Yüzyıl";
const YABANCI = { WhatsApp: "Vatsap", YouTube: "Yutub", Google: "Gugıl", Facebook: "Feysbuk", iPhone: "Ayfon" };
const HARF_ADI = {}; "a be ce çe de e fe ge he ı i je ke le me ne o ö pe re se şe te u ü ve ye ze".split(" ").forEach((o, i) => HARF_ADI["ABCÇDEFGHIİJKLMNOÖPRSŞTUÜVYZ"[i]] = o);
const S = "[\\p{L}\\p{N}_]", BAS = `(?<!${S})`, SON = `(?!${S})`, ON = "(?<![\\p{L}\\p{N}_.,])";                     // Python'daki \b, Türkçe harfleri de sözcük sayar
const EK = "(?:['’]([a-zçğıöşü]+))?", TAM = "(\\d{1,3}(?:\\.\\d{3})+|\\d+)";
const r = (s, f = "") => new RegExp(s, "gu" + f), duz = s => s.replaceAll(".", ""), kacis = s => s.replace(/\./g, "\\.");
export const kucuk = s => s.replaceAll("I", "ı").replaceAll("İ", "i").toLowerCase();

export function sayi(n) {
  n = BigInt(n); if (n === 0n) return "sıfır"; const p = [];
  for (const [d, ad] of [[1000000000n, "milyar"], [1000000n, "milyon"], [1000n, "bin"]]) { const k = n / d; n %= d; if (k) p.push(ad === "bin" && k === 1n ? ad : `${sayi(k)} ${ad}`); }
  const y = Number(n / 100n), a = Number(n % 100n); if (y) p.push(y === 1 ? "yüz" : `${BIRLER[y]} yüz`);
  p.push(ONLAR[Math.floor(a / 10)], BIRLER[a % 10]); return p.filter(Boolean).join(" ");
}
const unlu = s => [...kucuk(s)].filter(h => "aıoueiöü".includes(h)).at(-1) ?? "e";
function sira(n) {
  const s = sayi(n); if (s.endsWith("dört")) return s.slice(0, -1) + "düncü";
  const u = { a: "ı", ı: "ı", o: "u", u: "u", e: "i", i: "i", ö: "ü", ü: "ü" }[unlu(s)]; return s + ("aıoueiöü".includes(s.at(-1)) ? `nc${u}` : `${u}nc${u}`);
}
function ekle(o, ek) {
  if (!ek) return o; const m = /^[dt][ea](n?)(ki)?$/.exec(ek);
  if (m) ek = ("fstkçşhp".includes(o.at(-1)) ? "t" : "d") + ("aıou".includes(unlu(o)) ? "a" : "e") + m[1] + (m[2] ?? "");
  const u = unlu(o);
  if (u && !m) {
    const son = "aıoueiöü".includes(o.at(-1)), g = "aıou".includes(u) ? "a" : "e", d = { a: "ı", ı: "ı", o: "u", u: "u", e: "i", i: "i", ö: "ü", ü: "ü" }[u];
    if (/^y?[ae]$/.test(ek)) ek = (son ? "y" : "") + g; else if (/^y?[ıiuü]$/.test(ek)) ek = (son ? "y" : "") + d; else if (/^n?[ıiuü]n$/.test(ek)) ek = (son ? "n" : "") + d + "n";
    else if (/^y?l[ae]$/.test(ek)) ek = (son ? "y" : "") + "l" + g; else if (/^l[ıiuü]k?$/.test(ek)) ek = "l" + d + ek.slice(2);
  }
  if (o.endsWith("dört") && "aıoueiöü".includes(ek[0])) o = o.slice(0, -1) + "d"; return o + ek;
}
function ondalik(tam, kesir) {
  if (kesir === "5") return +tam === 0 ? "yarım" : sayi(tam) + " buçuk";
  const sifir = "sıfır ".repeat(kesir.length - kesir.replace(/^0+/, "").length); return `${sayi(tam)} virgül ${sifir}` + (/[1-9]/.test(kesir) ? sayi(kesir) : "");
}
const saat = (h, s, d, ek) => +s > 24 || +d > 59 ? h : ekle(sayi(s) + (+d ? ` ${+d < 10 ? "sıfır " : ""}${sayi(d)}` : ""), ek);
function para(h, t, k, b, ek) {
  const birim = { TL: "lira", "₺": "lira", $: "dolar", "€": "avro" }[b], alt = birim === "lira" ? "kuruş" : "sent"; let s = `${sayi(duz(t))} ${birim}`;
  if (k && +k) s += ` ${sayi(k.padEnd(2, "0"))} ${alt}`; return ekle(s, ek);
}
const AGDA = {"gmail": "cimeyl", "hotmail": "hotmeyl", "outlook": "autluk", "yahoo": "yahu", "google": "gugıl", "youtube": "yutub", "facebook": "feysbuk", "whatsapp": "vatsap", "github": "githab", "twitter": "tivitır", "linkedin": "linkdin", "icloud": "ayklaud", "wikipedia": "vikipedi", "www": "ve ve ve", "com": "kom", "co": "ko", "tr": "te re", "io": "i o", "ai": "a i", "tv": "te ve", "uk": "u ke", "q": "kü", "w": "ve", "x": "iks"}, ISARET = {".": "nokta", "@": "et", "-": "tire", "_": "alt tire", "/": "bölü", "?": "soru işareti", "=": "eşittir", "&": "ve", "#": "diyez", "+": "artı"};
const SONLUK = "com|net|org|edu|gov|info|biz|io|ai|co|app|dev|tv|tr", ROMA_ARD = "Dünya|Murat|Mehmet|Mustafa|Ahmet|Selim|Osman|Karl|Charles|Bölüm|Cilt|Kısım|Yüzyıl";
function adres(h, s, ek) {
  const k = /[./?!,;:…]*$/.exec(s), art = k[0].replace(/^\/+/, ""), o = [];
  for (const [p] of s.slice(0, k.index).replaceAll("İ", "i").toLowerCase().replace(/^https?:\/\//, "").matchAll(/[a-zçğıöşü]+|[0-9]+|[.@\-_/?=&#+]/g))
    o.push(ISARET[p] ?? AGDA[p] ?? (/^\d/.test(p) ? (p.length <= 4 ? sifirli(p) : [...p].map(sayi).join(" ")) : /[aeıioöuü]/.test(p) ? p : [...p].map(c => AGDA[c] ?? HARF_ADI[c.toUpperCase()]).join(" ")));
  return ekle(o.join(" "), ek) + art;
}
function adresler(t) {
  const W = "[\\p{L}\\p{N}_\\-]", y = "(?:/[^\\s'’\"”)]*)?";
  t = t.replace(r(`(?<![\\p{L}\\p{N}_@])([\\p{L}\\p{N}_.+\\-]+@${W}+(?:\\.${W}+)+)${EK}`), adres);
  t = t.replace(r(`(?<![\\p{L}\\p{N}_@])((?:https?://|www\\.)${W}+(?:\\.${W}+)*${y})${EK}`, "i"), adres);
  return t.replace(r(`(?<![\\p{L}\\p{N}_@./\\-])(${W}+(?:\\.${W}+)*\\.(?:${SONLUK})(?!${W}|\\.${S})${y})${EK}`), adres);
}
function roma(s) { if (!/^X{0,3}(?:IX|IV|V?I{0,3})$/.test(s)) return 0; const d = [...s].map(h => ({ I: 1, V: 5, X: 10 })[h]); return d.reduce((t, a, i) => t + (a < (d[i + 1] ?? 0) ? -a : a), 0); }
function romalar(t) {
  t = t.replace(r(`${BAS}((?:[Bb]ölüm|[Cc]ilt|[Kk]ısım|[Mm]adde|[Ee]k)\\s)([IVX]+)${SON}`), (h, o, s) => roma(s) ? o + sayi(roma(s)) : h);
  t = t.replace(r(`${BAS}([IVX]{2,}|I|[VX](?=\\.\\s(?:[a-zçğıöşü]|${ROMA_ARD})))\\.(?=\\s[a-zçğıöşüA-ZÇĞİÖŞÜ])`), (h, s) => roma(s) ? sira(roma(s)) : h);
  t = t.replace(r(`${BAS}([IVX]{2,})(?=\\s[Yy]üzyıl)`), (h, s) => roma(s) ? sira(roma(s)) : h);
  return t.replace(r(`${BAS}([IVX]{2,})${SON}${EK}`), (h, s, e) => roma(s) ? ekle(sayi(roma(s)), e) : h);
}
const BIRIM = {"km²": "kilometrekare", "km2": "kilometrekare", "cm²": "santimetrekare", "cm2": "santimetrekare", "m²": "metrekare", "m2": "metrekare", "cm³": "santimetreküp", "m³": "metreküp", "m3": "metreküp", "km": "kilometre", "cm": "santimetre", "mm": "milimetre", "m": "metre", "kg": "kilogram", "mg": "miligram", "gr": "gram", "g": "gram", "ml": "mililitre", "lt": "litre", "l": "litre", "L": "litre", "dk": "dakika", "sn": "saniye", "kWh": "kilovat saat", "kW": "kilovat", "W": "vat", "V": "volt", "kHz": "kilohertz", "MHz": "megahertz", "GHz": "gigahertz", "Hz": "hertz", "KB": "kilobayt", "MB": "megabayt", "GB": "gigabayt", "TB": "terabayt"};
const BIRIM_AD = Object.keys(BIRIM).sort((a, b) => b.length - a.length || (a < b ? -1 : 1)).join("|");
const sifirli = s => { const k = s.replace(/^0+/, ""); return [...Array(s.length - k.length).fill("sıfır"), ...(k ? [sayi(k)] : [])].join(" "); };
function kesir(h, no, a, b, ek) {
  a = +a; b = +b; const o = a === 7 && b === 24 ? "yedi yirmi dört" : no || a >= b || b > 10 ? `${sayi(a)} bölü ${sayi(b)}` : a === 1 && b === 2 ? "yarım" : a === 1 && b === 4 ? "çeyrek" : ekle(sayi(b), "de") + " " + sayi(a);
  return (no ?? "") + ekle(o, ek);
}
const ZAMAN = {"sn": "saniye", "s": "saniye", "saniye": "saniye", "dk": "dakika", "dakika": "dakika", "sa": "saat", "saat": "saat", "h": "saat", "gün": "gün", "hafta": "hafta", "ay": "ay", "yıl": "yıl"}, SAYILAN = {"dev": "devir", "kcal": "kilokalori", "Mbit": "megabit", "Gbit": "gigabit", "kişi": "kişi", "adet": "adet", "kelime": "kelime", "atım": "atım", "araç": "araç", "ton": "ton"}, PARA = { TL: "lira", "₺": "lira", $: "dolar", "€": "avro" };
const TANE = "kişi|adet|tane|paket|kutu|porsiyon|öğrenci|hane|ton|sayfa", AD = D => Object.keys(D).sort((a, b) => b.length - a.length || (a < b ? -1 : 1)).join("|");
const SAYI = "[-−]?\\d+(?:[.,]\\d+)*(?:\\s?[\\-–]\\s?\\d+(?:[.,]\\d+)*)?(?:\\s(?:bin|milyon|milyar))?", ONB = "(?<![\\p{L}\\p{N}_.,/])", SONB = "(?![\\p{L}\\p{N}_/])";
function payda(b, pay = "") {
  if (ZAMAN[b]) return ekle(ZAMAN[b], "de"); const o = b === "dL" ? "desilitre" : BIRIM[b] ?? b;
  return ["mg", "g", "gr", "kg"].includes(pay) && /litre|küp/.test(o) ? ekle(o, "de") : o + " başına";
}
// 3,30 TL/kWh -> kilovat saat başına 3,30 TL; 6,5 L/100 km -> 100 kilometrede 6,5 L
function oranlar(t) {
  const e = s => s ? "'" + s : "", z = AD(ZAMAN);
  t = t.replace(r(`${BAS}([₺$€])\\s?(\\d+(?:[.,]\\d+)*(?:\\s(?:bin|milyon|milyar)${SON})?)`), (h, b, s) => s + " " + b);
  t = t.replace(r(`(?<=\\d)\\s?([MG])bps${SON}`), " $1bit/sn");
  t = t.replace(r(`${ONB}(${SAYI})\\s?(L|lt|litre|kWh)/100\\s?km${SON}${EK}`), (h, s, b, k) => `100 kilometrede ${s} ${b}${e(k)}`);
  t = t.replace(r(`${ONB}(${SAYI})\\s?(TL|[₺$€])\\s?/\\s?([a-zçğıöşüA-Z]+[²³23]?)${SONB}${EK}`), (h, s, p, b, k) => `${payda(b)} ${s} ${p}${e(k)}`);
  t = t.replace(r(`${ONB}(${SAYI})\\s?(${AD({ ...BIRIM, ...SAYILAN })})/(${z}|${BIRIM_AD}|dL|${TANE})${SONB}${EK}`), (h, s, p, b, k) => p === "km" && ["s", "sa", "h"].includes(b) ? h : `${payda(b, p)} ${s} ${SAYILAN[p] ?? p}${e(k)}`);
  t = t.replace(r(`(?<![\\p{L}\\p{N}_/])(TL|[₺$€])/(${z}|${BIRIM_AD}|${TANE})${SONB}`), (h, p, b) => payda(b) + " " + PARA[p]);
  return t.replace(r(`(?<=\\d)(\\s(?:bin|milyon|milyar|trilyon))\\s?(TL${SON}|[₺$€])${EK}`), (h, c, p, k) => c + " " + ekle(PARA[p], k));
}
// Telefon, eksi/artı, derece, birim, kesir; ötekilerden önce çalışır
function olculer(t) {
  t = oranlar(t);
  t = t.replace(r(`(?<![\\p{L}\\p{N}_+])(?:(\\+90)\\s?|0\\s?)\\(?(\\d{3})\\)?[\\s\\-]?(\\d{3})[\\s\\-]?(\\d{2})[\\s\\-]?(\\d{2})${SON}`), (h, a, ...g) => (a ? "artı doksan " : "sıfır ") + g.slice(0, 4).map(sifirli).join(", "));
  t = t.replace(r(`${ON}(\\d+)\\.(\\d{1,2})(?=\\s?(?:(?:TL|${BIRIM_AD})${SON}|[₺$€°]))`), "$1,$2");
  t = t.replace(r(`(%\\s?\\d+)\\.(\\d{1,2})(?!${S}|\\.\\d)`), "$1,$2");
  t = t.replace(/(?<![^\s(])[-−](?=\d)/g, "eksi ").replace(/(?<![^\s(])\+(?=\d)/g, "artı ");
  t = t.replace(r(`(?<=\\d)\\s?°(?:\\s?([CF])${SON})?${EK}`), (h, b, e) => " " + ekle("derece" + (b === "F" ? " fahrenhayt" : ""), e));
  t = t.replace(r(`${ON}${TAM}(,\\d+)?\\s?km/(?:sa|s|h)${SON}${EK}`), (h, a, k, e) => `saatte ${a}${k ?? ""} ` + ekle("kilometre", e));
  t = t.replace(r(`(?<=\\d)\\s?(${BIRIM_AD})(?!${S}|/)${EK}`), (h, b, e) => " " + ekle(BIRIM[b], e));
  t = t.replace(/(?<=\d)\s?[x×]\s?(?=\d)/g, " çarpı ");
  t = t.replace(r(`(?<![\\p{L}\\p{N}_.,/])(\\d+)\\s1/2(?![\\p{L}\\p{N}_/])`), (h, a) => sayi(a) + " buçuk");
  return t.replace(r(`(?<![\\p{L}\\p{N}_.,/])([Nn]o[.:]?\\s?)?(\\d{1,3})/(\\d{1,3})(?![\\p{L}\\p{N}_/])${EK}`), kesir);
}
export function normalize(t) {
  t = romalar(adresler(t.normalize("NFC")));
  for (const k in KISALTMA) t = t.replace(r(`(?<!${S})${kacis(k)}`), KISALTMA[k]);
  for (const k in YABANCI) t = t.replace(r(BAS + k.replace(/i/gi, "[iıİ]") + EK, "i"), (h, e) => ekle(YABANCI[k], e));
  t = t.replace(r(`${BAS}(\\d{1,2})[./](\\d{1,2})[./](\\d{4})${SON}${EK}`), (h, g, a, y, e) => +g >= 1 && +g <= 31 && +a >= 1 && +a <= 12 ? ekle(`${sayi(g)} ${AYLAR[+a]} ${sayi(y)}`, e) : h);
  t = olculer(t);
  t = t.replace(r(`${BAS}(\\d{1,2}):(\\d{2})${SON}${EK}`), saat);
  t = t.replace(r(`${BAS}(\\d{1,2})\\.(\\d{2})['’]([dt][ea]n?)${SON}`), saat);
  t = t.replace(r(`${ON}((?<=[Ss]aat )\\d|[01]\\d|2[0-4])\\.([0-5]\\d)(?!${S}|[.,]\\d)${EK}`), saat);
  t = t.replace(r(`${ON}(\\d+)\\.(\\d{1,2})(?!${S}|[.,]\\d)${EK}`), (h, a, k, e) => ekle(ondalik(a, k), e));
  t = t.replace(r(`${BAS}${TAM}(?:,(\\d{1,2}))?\\s?(TL${SON}|[₺$€])${EK}`), para);
  t = t.replace(r(`%\\s?${TAM}(?:,(\\d+))?${EK}`), (h, a, k, e) => ekle("yüzde " + (k ? ondalik(duz(a), k) : sayi(duz(a))), e));
  t = t.replace(r(`${ON}(\\d{1,3})\\.(?=\\s(?:Dünya Savaş|(?:${SIRA_ARD})(?:[dt][ea]n?|s?[ıiuü](?:n?[dt][ea]n?|n[ıiuü]n?|n[ae])?)?${SON}))`), (h, n) => sira(n));
  t = t.replace(r(`${ON}(\\d{1,3})\\.['’](?=l[iıuü]k)`), (h, n) => sira(n));
  t = t.replace(r(`${BAS}(\\d+)\\.(?=\\s[a-zçğıöşü])`), (h, n) => sira(n));
  t = t.replace(r(`${BAS}${TAM},(\\d+)${EK}`), (h, a, k, e) => ekle(ondalik(duz(a), k), e));
  t = t.replace(r(`${BAS}${TAM}(?!\\d)${EK}`), (h, a, e) => ekle(a[0] === "0" && a.length > 1 && !a.includes(".") ? sifirli(a) : sayi(duz(a)), e));
  t = t.replace(r(`${BAS}([A-ZÇĞİÖŞÜ]{2,6})${SON}${EK}`), (h, a, e) => [...a].every(c => c in HARF_ADI) && (HARFLI.has(a) || !/[AEIİOÖUÜ]/.test(a)) ? ekle([...a].map(c => HARF_ADI[c]).join(" "), e) : h);
  return t.replace(/\s+/g, " ").trim();
}

const DUZELT = { q: "k", w: "v", x: "ks", î: "i", é: "e", ñ: "n", ä: "a" }, UNLU = "aeıioöuü";
const sozcukler = o => { const s = [...kucuk(o)].map(h => DUZELT[h] ?? h).join("").replace(r(`(?<=${S})['’](?=${S})`), ""); return [...s.matchAll(/([a-zçğıöşüâû]+)([^a-zçğıöşüâû]*)/g)].map(m => [m[1], m[2]]); };
function birimler(w) {
  const c = [];
  for (let i = 0; i < w.length; i++) if (w[i] !== "ğ") c.push(w[i]); else if (c.length && UNLU.includes(c.at(-1))) { const u = c.at(-1); c[c.length - 1] = u + ":"; if (w[i + 1] === u) i++; }
  return c;
}
function durak(p, son) {
  for (const i of "?!") if (p.includes(i)) return i;
  return son || p.includes(".") || p.includes("…") ? "." : /[,;:()\[\]«»“”"]|\s[-–—]|[–—]/.test(p) ? "," : " ";
}
/** Okunuş -> simge dizisi (yazı olarak): "<bas>", birimler, duraklar, "<son>" */
export function kodla(okunus) {
  const D = ["<bas>"]; let once = null;                                             // yalnızca ğ'den oluşan sözcük birim vermez
  sozcukler(okunus).forEach(([w, p]) => { const b = birimler(w); if (b.length) { if (once !== null) D.push(durak(once, false)); D.push(...b); once = p; } });
  if (once !== null) D.push(durak(once, true)); return [...D, "<son>"];
}
export function cumleler(metin, enCok = 220) {
  const c = [];
  for (const satir of metin.split(/\n+/)) for (let s of normalize(satir).split(/(?<=[.!?…])[\"”’')]*\s+/)) {
    while (s.length > enCok) {
      const bul = x => { const k = s.slice(0, enCok).lastIndexOf(x); return k >= 60 ? k : -1; }; let k = Math.max(bul(", "), bul("; "));
      k = k > 0 ? k + 1 : Math.max(s.slice(0, enCok).lastIndexOf(" "), 0) || enCok; c.push(s.slice(0, k).replace(/[,; ]+$/, "") + ","); s = s.slice(k).trim();
    }
    c.push(s);
  }
  return c.filter(s => sozcukler(s).length);
}
/** Seslendirilen sözcükler, yazıldıkları gibi */
export const sozler = okunus => sozcukler(okunus).map(([w]) => w).filter(w => birimler(w).length);
