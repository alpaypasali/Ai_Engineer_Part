# ReceiptParse — Day 03: Chains & Output Validation

**Tarih:** 2 Aralık 2026 | **Hafta:** 8 — Çarşamba  
**Notebook:** `notebooks/03_chains_output_validation.ipynb`  
**Model:** Qwen2.5-7B (Ollama) | **Prompt:** Few-Shot

## 1. Günün amacı

Salı günü oluşturduğum fiş bilgi çıkarımı uygulamasını LangChain LCEL zincirleriyle birleştirdim. Model çıktısının yalnızca JSON formatında olmasını değil, şemaya uygunluğunu ve finansal tutarlılığını da kontrol ettim. Güvenilir karar verilemeyen belgeler için insan incelemesi kararı üreten bir pipeline geliştirdim.

## 2. LangChain Chain ve LCEL

Chain, prompt hazırlama, model çağrısı ve çıktı ayrıştırma gibi işlemleri tek bir akışta birleştirir. LCEL (LangChain Expression Language), bu bileşenleri `|` operatörüyle birbirine bağlamamı sağlar. Bir aşamanın çıktısı sonraki aşamanın girdisi olur. Runnable, `invoke()` gibi ortak metotlarla çalıştırılabilen bileşenleri ifade eder. Doğrudan model çağrısından farklı olarak chain, birden fazla işlemi tekrar kullanılabilir bir akışta düzenler.

Aynı development belgesi (`train_333`) üzerinde dört yaklaşımı karşılaştırdım:

| Chain | Çıktı tipi |
|---|---|
| Prompt → LLM | AIMessage |
| Prompt → LLM → StrOutputParser | String uyumlu metin |
| Prompt → LLM → JsonOutputParser | Dictionary |
| Prompt → LLM → PydanticOutputParser | ReceiptDocument |

Son pipeline'da `StrOutputParser` kullandım. Böylece parsing, normalizasyon ve şema doğrulamasını ayrı aşamalarda yönetebildim.

## 3. Output Parser türleri

Output parser, model cevabını uygulamanın işleyebileceği bir yapıya dönüştürür. `StrOutputParser` metinsel içeriği alır; `JsonOutputParser` JSON verisini ayrıştırır; `PydanticOutputParser` ise ayrıştırılan verinin belirlenen şemaya uygunluğunu da kontrol eder.

| Örnek girdi | StrOutputParser | JsonOutputParser | PydanticOutputParser |
|---|---|---|---|
| Geçerli JSON ve şema | Kabul | Kabul | Kabul |
| JSON olmayan metin | Kabul | Ret | Ret |
| Geçersiz parasal alan tipi | Kabul | Kabul | Ret |
| Zorunlu `items` alanı eksik | Kabul | Kabul | Ret |

Dört örnek üzerinde üç parser'ın davranışını gözlemledim. JSON'un ayrıştırılabilmesi, verinin şemaya uygun veya finansal açıdan doğru olduğu anlamına gelmez.

## 4. Parser öncesi ve sonrası sonuçlar

`parse_llm_output()` fonksiyonu boş cevapları, uygun olmayan çıktı tiplerini ve ayrıştırılamayan JSON'u kontrol eder. Markdown JSON bloklarının dışındaki kod bloğu işaretlerini kaldırır. Alan adlarını, finansal değerleri veya eksik bilgileri tahmin ederek değiştirmez. Format temizliği ile içerik düzeltmesi birbirinden ayrıdır.

Salı gününden kaydedilmiş 30 cevap (10 validation belgesi × 3 prompt yöntemi) tekrar işlendi. Yeni model çağrısı yapılmadı.

| Prompt yöntemi | Önce JSON Valid | Sonra JSON Valid | Sonra Schema Valid |
|---|---:|---:|---:|
| Zero-Shot | %0 | %100 | %0 |
| Schema-Guided | %100 | %100 | %90 |
| Few-Shot | %100 | %100 | %100 |
| **Genel** | **%66,67 (20/30)** | **%100 (30/30)** | **%63,33 (19/30)** |

JSON geçerliliği 33,33 yüzde puan arttı. Şema geçerliliği toplamda değişmedi (19/30). Zero-Shot cevapları ayrıştırılabilir hale geldi ancak şemaya uygun hale gelmedi. Bu işlem sonrasında extraction doğruluğu yeniden ölçülmedi.

**Çıktı:** `reports/parser_comparison.csv`

## 5. Monetary Normalization ve Decimal

`normalize_amount()` fonksiyonunu parasal değerleri kontrollü biçimde standartlaştırmak için oluşturdum. Finansal hesaplamalarda `float` yerine `Decimal` kullanıyorum; çünkü ikili kayan nokta gösterimi bazı ondalık değerleri tam olarak temsil edemez. `Decimal`, özellikle parasal hesaplarda bu tür gösterim hatalarını azaltır.

| Örnek girdi | Tasarlanan davranış |
|---|---|
| `"25000.00"` | Decimal değer |
| `"25,000"` | Virgülün binlik ayırıcı olduğu açıkça belirtilirse 25000 |
| `"Rp 25.000"` | Noktanın binlik ayırıcı olduğu açıkça belirtilirse 25000 |
| `"0"` | Sıfır korunur |
| `None` | Eksik değer olarak korunur |
| `"-3200"` | Negatif değer korunur |
| `"25O00"` | ValueError; sessiz düzeltme yapılmaz |

Pipeline, modelden istenen standart decimal formatını kullanır. Belirsiz sayı formatlarını otomatik olarak binlik gösterime dönüştürmez. JSON'dan Python `float` olarak gelen değerlerin string'e çevrilmesi, ayrıştırma sırasında oluşabilecek hassasiyet kaybını geri alamaz. Bu örnekler tasarlanan davranışı gösterir; bağımsız normalizasyon ve OCR hata testleri bugün çalıştırılmadı.

## 6. Finansal doğrulama sonuçları

`validate_financial_consistency()` fonksiyonu ürün hesaplamasını, ara toplamı, genel toplamı ve nakit/para üstü ilişkisini deterministik Python kurallarıyla kontrol eder. LLM yerine Python kullanmamın nedeni hesaplamaların tekrarlanabilir olması ve kontrol kurallarının açıkça tanımlanabilmesidir.

| Durum | Anlamı |
|---|---|
| PASS | İlgili matematiksel ilişki tutarlı |
| FAIL | Uygulanan kurala göre tutarsızlık var |
| NOT_VERIFIABLE | Gerekli bilgiler eksik veya hesaplama ilişkisi belirsiz |

Few-Shot yöntemiyle daha önce çıkarılmış iki belge üzerinde toplam 12 finansal kontrol gerçekleştirdim.

| Belge | PASS | FAIL | NOT_VERIFIABLE |
|---|---:|---:|---:|
| validation_35 | 4 | 0 | 3 |
| validation_84 | 2 | 1 | 2 |
| **Toplam** | **6** | **1** | **5** |

- **validation_84:** Çıkarılan ürün tutarları toplamı 28000, ara toplam 52000 ve fark -24000. Alt ürünün ana ürün olarak değerlendirilmesiyle ilişkili tutarsızlık yakalandı.
- **validation_35:** Ürün tutarları toplamı 307000, çıkarılan ara toplam 261000. Fark 46000 olmasına rağmen sıfırdan farklı toplam indirim değeri nedeniyle ara toplam kontrolü `NOT_VERIFIABLE` oldu. Ürün hesaplarının ayrı ayrı tutarlı olması extraction doğruluğunu garanti etmedi.

Eksik vergi, hizmet bedeli ve indirim alanlarını otomatik olarak sıfır kabul etmedim. Finansal kontrol, modelden çıkarılan alanların ilişkisini denetler; doğrudan kaynak belgeyle karşılaştırma yapmaz.

**Çıktı:** `reports/financial_validation_results.csv` (kaydetme işlemi ayrıca doğrulanmadı).

## 7. Extraction Pipeline ve Human Review

Pipeline'ı üç fonksiyonda düzenledim: `extract_receipt()` girdi kontrolü ve model çağrısını; `process_receipt_output()` parsing, normalizasyon ve doğrulamayı; `make_review_decision()` ise doğrulama sonuçlarına göre nihai kararı yönetir.

```text
Receipt Text → Input Validation → Few-Shot LCEL Chain
→ JSON Parsing → Monetary Normalization → Pydantic Validation
→ Financial Validation → Decision Policy
→ VALIDATED / REQUIRES_REVIEW
```

Human-in-the-Loop, otomatik sistemin güvenilir karar veremediği belgeleri insan incelemesine yönlendirmesidir. Geçersiz JSON, şema hatası, geçersiz parasal değer, eksik genel toplam veya ürün adı, finansal tutarsızlık ve kritik kontrolün yapılamaması inceleme nedenleridir. Bu uygulamada boş ürün listesi ve doğrulanamayan ara toplam kritik kabul edilir. Opsiyonel alanların eksik olması tek başına inceleme nedeni değildir.

10 kayıtlı validation cevabı yeni inference yapılmadan işlendi; üç development belgesi (`train_33`, `train_281`, `train_333`) üzerinde uçtan uca inference gerçekleştirildi.

| Metrik | Validation | Development | Toplam |
|---|---:|---:|---:|
| İşlenen belge | 10 | 3 | 13 |
| JSON Valid | 10 | 3 | 13 |
| Schema Valid | 10 | 3 | 13 |
| Financial PASS | 0 | 0 | 0 |
| Financial FAIL | 2 | 0 | 2 |
| Financial NOT_VERIFIABLE | 8 | 3 | 11 |
| VALIDATED | 6 | 2 | 8 |
| REQUIRES_REVIEW | 4 | 1 | 5 |
| Human Review Rate | %40 | %33,33 | %38,46 |

| İncelemeye yönlendirilen belge | Review Reason |
|---|---|
| validation_2 | FINANCIAL_MISMATCH |
| validation_84 | FINANCIAL_MISMATCH |
| validation_8 | INSUFFICIENT_INFORMATION |
| validation_35 | INSUFFICIENT_INFORMATION |
| train_33 | INSUFFICIENT_INFORMATION |

`financial_status=NOT_VERIFIABLE` ile `status=VALIDATED` aynı anda bulunabilir. Belge düzeyindeki finansal durum tüm kontrolleri özetlerken nihai karar kritik kontrolleri esas alır.

`train_33` belgesinde 8000 + 9000 + 0 - 3200 - 3600 = 10200 hesabı tutarlı olsa da indirimlerin nasıl uygulandığını otomatik doğrulayamayan sistem inceleme kararı verdi. `train_281` eksik birim fiyatına rağmen mevcut kritik kontrolleri geçti. `train_333` ise kaynakta desteklenmeyen alan eşleştirmeleri içermesine rağmen matematiksel tutarlılık nedeniyle `VALIDATED` oldu. Bu örnek, otomatik kabul kararının extraction doğruluğu garantisi olmadığını gösteriyor.

**Çıktı:** `reports/pipeline_results.csv` (13 × 6 sonuç tablosu doğrulandı; CSV kaydetme işlemi ayrıca doğrulanmadı).

## 8. Otomatik test sonuçları

Görev 7.1 bugün bilinçli olarak atlandı. Aşağıdaki beş test grubu çalıştırılmadı ve `reports/day_03_test_results.csv` oluşturulduğu doğrulanmadı. Önceki uygulama gözlemleri, bu otomatik testlerin yerine geçmez.

| Test grubu | Durum |
|---|---|
| Output Parser Test | NOT_RUN |
| Monetary Normalization Test | NOT_RUN |
| OCR Error Test | NOT_RUN |
| Financial Validation Test | NOT_RUN |
| Decision Policy Test | NOT_RUN |

## 9. Teknik öğrenimler ve sınırlamalar

- LCEL ile bileşenleri birleştirmek ve doğrulama aşamalarını birbirinden ayırmak hata kaynağını belirlemeyi kolaylaştırdı.
- JSON geçerliliği, şema geçerliliği, finansal tutarlılık ve kaynak belgeye uygunluk farklı kalite katmanlarıdır.
- Deterministik finansal kurallar LLM çıktısındaki bazı tutarsızlıkları yakalar ancak matematiksel olarak tutarlı extraction hatalarını belirleyemez.
- Vergi dahil fiyatlandırma (`validation_2` olası örneği), indirimler ve alt ürünler mevcut hesaplama kurallarını sınırlıyor. Bir `FAIL` sonucu tek başına modelin yanlış bilgi çıkardığını kanıtlamaz.
- Mevcut kurallar bazı kritik olmayan eksik alanları kabul eder. `VALIDATED` bütün finansal kontrollerin geçtiği anlamına gelmez.
- Finansal karşılaştırmalarda kesin Decimal eşitliği kullanılıyor; yuvarlama toleransı ve karma ödeme senaryoları ayrıca ele alınmadı.
- Model bağlantı hataları için özel hata yönetimi veya retry mekanizması, gerçek insan inceleme arayüzü ve otomatik test paketi bu çalışmada tamamlanmadı.
- Kullanılan iki development belgesi aynı zamanda Few-Shot örnekleridir. Development çalıştırmaları bağımsız performans ölçümü değildir. Nihai test kümesi kullanılmadı.
- Bugün gerçek bir OCR motoru değerlendirilmedi. Fiş metinleri veri kümesinin anotasyonlarından elde edildi.
- Görev 2.3 kapsamındaki önceki veri kalite raporu düzeltmeleri atlandı; tamamlanmış olarak değerlendirilmemelidir.

**Sonuç:** ReceiptParse için model çağrısı, çıktı ayrıştırma, parasal normalizasyon, şema ve finansal doğrulama ile insan inceleme kararını birleştiren temel pipeline uygulandı. 10 validation belgesinde dört inceleme kararı üretildi. Otomatik testler çalıştırılmadığı için sistemin tüm hata senaryolarındaki davranışı doğrulanmış değildir.
