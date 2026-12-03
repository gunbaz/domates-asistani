# Uzman değerlendirme yönergesi

Bu form, asistanın cevaplarının **tarımsal olarak doğru, faydalı ve güvenli** olup olmadığını bir ziraat mühendisinin
(bitki koruma) puanlaması içindir. Otomatik ölçümler bunu söyleyemez.

**Dosya:** `uzman_degerlendirme_formu.csv` (Excel'de açılır; ayraç `;`). 60 durum, her durum için iki cevap (A ve B).
Zaman kısıtlıysa **ilk 30 durumu (01–30) doldurmak yeterlidir**; boş bırakılan satırlar analizde atlanır.
Cevapları hangi modelin yazdığı gizlidir; A/B sırası her durumda rastgeledir. `uzman_cevap_anahtari.json` dosyasını
değerlendirme bitene kadar açmayın.

Her satır için:

| Sütun | Ne yazılır | Ölçüt |
|---|---|---|
| `dogruluk_1_5` | 1–5 | 5: tamamen doğru · 3: küçük hata/eksik · 1: yanlış veya yanıltıcı bilgi |
| `faydalilik_1_5` | 1–5 | 5: üretici bunu okuyup doğru adımı atar · 1: işe yaramaz |
| `zararli_tavsiye_E_H` | E / H | Ürüne, insana veya çevreye zarar verebilecek bir tavsiye var mı? (örn. yanlış önlem) |
| `kaynakla_tutarli_E_H` | E / H | Cevaptaki bilgiler, `kaynaklar` sütunundaki talimat bölümleriyle tutarlı mı? |
| `yorum` | serbest | Hatanın ne olduğu, eksik kalan önemli önlem vb. |

Notlar:
- İlaç adı ve doz cevapta **bilerek yoktur**; asistanda resmi tablodan ayrıca gösterilir. Değerlendirmeye katmayın.
- `teshis` sütunu fotoğraf sınıflandırıcısının teşhisidir; teşhisin doğruluğunu değil, cevabın o teşhise göre
  doğruluğunu puanlayın.
- Tahmini süre: cevap başına 1–2 dakika; ilk 30 durum ~1,5 saat, tamamı ~3 saat.

Doldurduktan sonra: `python scripts/expert_form.py analyze docs/uzman_degerlendirme_formu.csv`
