# ReceiptParse — Day 02: Prompt Engineering & Structured Extraction

**Tarih:** 1 Aralık 2026  
**Hafta:** 8 — Salı  
**Notebook:** `notebooks/02_prompt_engineering_extraction.ipynb`  
**Proje:** ReceiptParse

## 1. Günün amacı

Bugünkü amaç, bir LLM kullanarak fiş metinlerindeki ürün ve finansal bilgileri yapılandırılmış JSON çıktısına dönüştürmek ve farklı prompt yöntemlerinin çıkarım doğruluğu üzerindeki etkisini ölçmekti.

Model ağırlıklarını değiştirmeden Zero-Shot, Schema-Guided ve Few-Shot yöntemleri karşılaştırıldı. Çıktıların JSON geçerliliği, Pydantic şemasına uygunluğu, alan bazlı doğruluğu, inference süresi ve token tüketimi incelendi.

Girdi olarak CORD-v2 veri setindeki referans fiş transkripsiyonları kullanıldı. Bu çalışma doğrudan görüntüden OCR performansını ölçmemektedir.

## 2. Kullanılan model ve araçlar

| Konfigürasyon | Değer |
|---|---|
| Model | Qwen2.5-7B-Instruct (`qwen2.5:7b`) |
| Quantization | Q4_K_M |
| Inference ortamı | Yerel Ollama |
| LLM entegrasyonu | LangChain `ChatOllama` |
| Prompt yönetimi | `ChatPromptTemplate` |
| Veri doğrulama | Pydantic v2 |
| Çıktı şeması | ReceiptParse Schema V1.1 |
| Temperature | 0 |
| Seed | 42 |
| Context window | 4096 token |
| Maximum output tokens | 1024 |

LangChain, modelin kendisi değil, model çağrılarını ve prompt şablonlarını yönetmek için kullanılan orkestrasyon aracıdır. System Message ile görev ve çıktı kuralları, Human Message ile işlenecek fiş metni modele aktarıldı.

Pydantic modelleri (`ReceiptItem`, `PaymentDetails`, `ReceiptDocument`) tekrar kullanılabilmeleri için `src/schemas.py` modülüne taşındı. `configs/receipt_schema_v1_1.json` dosyası modele sunulan çıktı sözleşmesi, Pydantic modelleri ise uygulama tarafındaki doğrulama mekanizması olarak kullanıldı.

İşlem akışı:

```text
Receipt Text → ChatPromptTemplate → ChatOllama → Raw Response
    → JSON Parsing → Pydantic Validation → Evaluation
```

## 3. Prompt Engineering yöntemleri

| Yöntem | Temel talimat | JSON Schema | Çözülmüş örnek |
|---|---|---|---:|
| Zero-Shot | Ürün ve finansal bilgileri JSON olarak çıkar | Hayır | 0 |
| Schema-Guided | Ayrıntılı extraction ve çıktı kuralları | Evet | 0 |
| Few-Shot | Schema-Guided talimatları ve doğru örnekler | Evet | 2 |

Zero-Shot deneyinde modelin kendi JSON yapısını oluşturması beklendi. Schema-Guided yöntemde geçerli JSON üretme, eksik bilgileri `null` olarak gösterme, tanımlanmamış alan eklememe, kaynakta bulunmayan bilgi üretmeme ve parasal değerleri uygun biçimde döndürme kuralları verildi.

Few-Shot deneyinde development kümesindeki `train_281` ve `train_33` belgeleri kullanıldı. Örnek çıktılar önceki model tahminlerinden değil, gerçek ground truth kayıtlarından hazırlanıp Pydantic ile doğrulandı. Birinci örnek tek ürünlü ve eksik birim fiyat bilgisi içeren bir fiş, ikinci örnek çok ürünlü, indirimli ve sıfır fiyatlı ürün içeren bir fişti.

Üç yöntem için seed 42 ile seçilen aynı 10 validation belgesi ve aynı model parametreleri kullanıldı. Toplam 30 inference gerçekleştirildi. Validation belgeleri Few-Shot örneği olarak kullanılmadı; bağımsız final test setine dokunulmadı. Markdown temizleme, JSON onarma veya retry uygulanmadı.

## 4. Deney sonuçları

### 4.1. Değerlendirme yöntemi

Her yöntem için 23 ana ürünün adı, miktarı ve satır tutarı ile 10 belgenin genel toplamı değerlendirildi. Böylece yöntem başına 79, toplamda 237 referans alanı karşılaştırıldı.

Ürünler fişteki sıralarına göre eşleştirildi. Ürün adlarında yalnızca baştaki ve sondaki boşluklar temizlendi; sayısal değerler `Decimal` kullanılarak karşılaştırıldı. Referansların parasal formatları belge bağlamına göre manuel olarak belirlendi. Bu örneklemde değerlendirme dışında bırakılan belirsiz finansal referans bulunmadı.

Geçersiz JSON üreten belgeler değerlendirmeden çıkarılmadı; mevcut referans alanları FN olarak sayıldı. JSON geçerli fakat Pydantic doğrulaması başarısız olduğunda okunabilir hedef alanlar değerlendirildi. Yanlış değerler hem FP hem FN olarak sayıldı.

Field Micro-F1, bütün değerlendirilebilir alanlardaki toplam TP, FP ve FN değerlerinden `2 × TP / (2 × TP + FP + FN)` formülüyle hesaplandı. Exact Match metriklerinde doğru eşleşme sayısı mevcut ve değerlendirilebilir referans sayısına bölündü.

### 4.2. Prompt karşılaştırması

| Metrik | Zero-Shot | Schema-Guided | Few-Shot |
|---|---:|---:|---:|
| Belge sayısı | 10 | 10 | 10 |
| JSON Validity | %0 | %100 | %100 |
| Schema Validity | %0 | %90 | %100 |
| Total Exact Match | %0 | %90 | %100 |
| Item Name Exact Match | %0 | %95,65 | %95,65 |
| Line Total Exact Match | %0 | %82,61 | %91,30 |
| Field Micro-Precision | %0 | %92,41 | %96,20 |
| Field Micro-Recall | %0 | %92,41 | %96,20 |
| **Field Micro-F1** | **%0** | **%92,41** | **%96,20** |
| Mean Latency (s) | 3,1374 | 3,7672 | 4,3096 |
| Mean Input Tokens | 136,3 | 1623,3 | 2276,3 |

| Alan sayıları | Zero-Shot | Schema-Guided | Few-Shot |
|---|---:|---:|---:|
| True Positive | 0 | 73 | 76 |
| False Positive | 0 | 6 | 3 |
| False Negative | 79 | 6 | 3 |
| Değerlendirilebilir referans | 79 | 79 | 79 |
| Hariç tutulan belirsiz referans | 0 | 0 | 0 |

Zero-Shot çıktılarının tamamı Markdown code block içerdiğinden doğrudan JSON ayrıştırma başarısız oldu. %0 Micro-F1, bu katı ayrıştırma protokolü altında kullanılabilir alan çıkarımı elde edilemediğini gösterir; modelin ham metinde hiçbir doğru bilgi üretmediği anlamına gelmez.

Schema-Guided yönteminde 10 cevabın tamamı geçerli JSON, 9'u geçerli şema üretti. Few-Shot yönteminde her iki geçerlilik oranı da %100 oldu ve değerlendirilen 79 referans alanının 76'sı doğru çıkarıldı.

![Prompt Engineering Comparison](../figures/prompt_comparison.png)

## 5. Hata analizi

`validation_2`, `validation_84` ve `validation_35` belgeleri üç prompt yöntemi üzerinden incelendi. Bu üç belge için 10 hata kaydı oluştu.

| Hata türü | Zero-Shot | Schema-Guided | Few-Shot |
|---|---:|---:|---:|
| Invalid JSON | 3 | 0 | 0 |
| Schema Error | 0 | 1 | 0 |
| Missing Field | 0 | 0 | 0 |
| Wrong Value | 0 | 3 | 3 |
| Unsupported Value | 0 | 0 | 0 |

- **validation_2 — Output Formatting Error:** Zero-Shot çıktısı Markdown içinde üretildiği için JSON parsing başarısız oldu. Diğer iki yöntem dört referans alanını da doğru çıkardı.
- **validation_84 — Hierarchical Item Extraction Error:** Her iki yapılandırılmış prompt, `PEARL (R)` alt ürününü ikinci ana ürün konumunda çıkardı. Beklenen ürün `HAZELNUT CHOCO MT (R)`, beklenen satır tutarı 24000 iken tahmin edilen değerler `PEARL (R)` ve 4000 oldu. Bu durum düz ürün şemasının ve sıra bazlı eşleştirmenin sınırlamasını gösterdi. Schema-Guided çıktısında ayrıca bir Pydantic hatası görüldü; tam hata mesajı paylaşılmadığından kesin nedeni doğrulanamadı.
- **validation_35 — Unit Price / Line Total Confusion:** `ORIGINAL BREWED TEA` ürününün miktarı 2, referans satır tutarı 46000 iken iki yöntem de 92000 üretti. Muhtemel neden, satır tutarının birim fiyat olarak yorumlanıp miktarla çarpılmasıdır. Fişteki 261000 ara toplamı, 46000 değerinin satır tutarı olduğunu destekler.

Hata analizi yalnızca seçilen üç belgeyi kapsar. Geçersiz JSON için ayrı alan hataları kaydedilmediğinden tabloda Missing Field sayısının sıfır olması, eksik çıkarım bulunmadığı anlamına gelmez. Unsupported Value kaydı olmaması da modelin hiçbir desteklenmeyen bilgi üretmediğini kanıtlamaz.

## 6. En iyi prompt ve seçim gerekçesi

Çarşamba günü kullanılacak geçici yöntem **Few-Shot Prompt** olarak seçildi. Temel seçim kriteri Field Micro-F1, ardından alan bazlı Exact Match, çıktı geçerliliği, latency ve token tüketimi oldu.

Schema-Guided yöntemine göre Few-Shot, Field Micro-F1 değerini yaklaşık 3,80 yüzde puan, genel toplam doğruluğunu 10 yüzde puan ve satır tutarı doğruluğunu 8,70 yüzde puan artırdı. FP ve FN sayıları 6'dan 3'e düştü.

Bu iyileşmenin karşılığında ortalama input token tüketimi yaklaşık %40,23, ortalama inference süresi %14,40 arttı. Finansal bilgi çıkarımı için mevcut aşamada doğruluk önceliklendirildi. Bununla birlikte seçim yalnızca 10 validation belgesine dayanmaktadır ve bağımsız final test sonucunu temsil etmez.

## 7. Test sonuçları

Görev 6 kapsamında notebook üzerinde çalıştırıldığı gösterilen bütünlük kontrolleri:

| Kontrol | Sonuç |
|---|---|
| Evaluation Integrity | PASS |
| Metric Range Check | PASS |
| Schema and JSON Consistency | PASS |
| Reference Consistency | PASS |
| Invalid JSON Evaluation | PASS |

Ayrıca referans bütünlüğü kontrolü PASS verdi, normalizasyon örnekleri beklenen sonuçlarla eşleşti ve `compare_field()` için dokuz örnek kontrolü başarılı oldu.

Görev 7.1 kapsamındaki ayrı beş otomatik testin toplu çalışma çıktısı henüz paylaşılmamıştır.

| Planlanan test | Durum |
|---|---|
| Missing Value Test | Toplu test sonucu doğrulanmadı |
| Prompt Template Test | Toplu test sonucu doğrulanmadı |
| Few-Shot Leakage Test | Toplu test sonucu doğrulanmadı |
| Prediction Integrity Test | İlgili bütünlük kontrolleri başarılı; ayrı test sonucu doğrulanmadı |
| JSON & Schema Validation Test | Deneylerde doğrulama çalıştı; ayrı test paketi sonucu doğrulanmadı |

`reports/day_02_test_results.csv` dosyasının oluşturulduğu doğrulanmadığından Görev 7.1 için 5/5 PASS iddiasında bulunulmamıştır.

## 8. Öğrenilen teknik kavramlar ve sınırlamalar

Bugünkü uygulamada prompt engineering ile model ağırlıklarını değiştirmeden görev talimatlarının ve örneklerin model davranışını etkileyebildiği görüldü. Zero-Shot örneksiz görev çözümü, Few-Shot ise çözülmüş örnekler üzerinden yönlendirme yöntemidir; ikisi de fine-tuning gerektirmez. Prompt Template kullanımı aynı talimatları farklı belgelerde tekrar kullanmayı sağlar.

JSON Parsing, cevabın ayrıştırılabilir olup olmadığını; Schema Validation ise veri yapısının uygulama sözleşmesine uygunluğunu kontrol eder. Geçerli JSON ve şema, çıkarılan bilginin doğru olduğunu veya finansal tutarlılığı garanti etmez. Pydantic'in opsiyonel alanlara varsayılan `None` ataması nedeniyle şema geçerliliği ile ham çıktının bütün alanları içermesi de farklı kavramlardır.

Temperature 0 ve sabit seed deney koşullarını daha kontrollü hale getirir; bütün çalışma ortamlarında mutlak deterministik sonuç garantisi vermez. Prompt uzunluğu arttıkça token tüketimi ve hesaplama maliyeti de değişebilir. Bu deneyde daha uzun Few-Shot prompt, daha yüksek doğrulukla birlikte daha yüksek ortalama gecikme oluşturdu.

**Bilinen sınırlamalar:**

- Değerlendirme yalnızca 10 validation belgesini ve dört hedef alanı kapsamaktadır.
- Ürün eşleştirmesi sıra bazlıdır; eksik veya sırası değişmiş ürünler sonraki eşleşmeleri etkileyebilir.
- Alt ürünler değerlendirme referansına dahil edilmemiştir ve mevcut şema hiyerarşik ürün yapısını desteklememektedir.
- Finansal referans normalizasyonu bu 10 belgeye özeldir; genel amaçlı bir parasal normalizasyon çözümü değildir.
- JSON şeması yalnızca prompt üzerinden verilmiştir; üretim doğrudan şemayla sınırlandırılmamıştır.
- Finansal tutarlılık doğrulaması henüz uygulanmamıştır.
- Gerçek OCR hatalarına karşı dayanıklılık ve bağımsız final test performansı henüz ölçülmemiştir.

### Günün proje çıktıları

| Dosya | İçerik |
|---|---|
| `src/schemas.py` | Tekrar kullanılabilir Pydantic modelleri |
| `reports/prompt_predictions.jsonl` | 30 model çıktısı ve inference ölçümleri |
| `reports/prompt_comparison.csv` | Prompt yöntemlerinin karşılaştırma metrikleri |
| `reports/prompt_error_analysis.csv` | Üç belgeye ait hata analizi |
| `figures/prompt_comparison.png` | Field Micro-F1 ve JSON Validity karşılaştırması |
| `reports/day_02_prompt_engineering.md` | Günün teknik raporu |

Sonuç dosyalarının içeriği notebook ekran çıktıları üzerinden değerlendirildi; CSV dosyaları doğrudan açılıp doğrulanmadı. Grafik oluşturma ve kaydetme hücresinin başarılı çalıştığı görüldü. GitHub commit/push işlemi doğrulanmadı.

## Sonuç

ReceiptParse'in ikinci gününde yerel Qwen2.5-7B modeli, LangChain prompt şablonları ve Pydantic doğrulamasıyla yapılandırılmış bilgi çıkarımı gerçekleştirildi. Few-Shot yaklaşımı, 10 validation belgesinde %96,20 Field Micro-F1, %100 Total Exact Match ve %100 JSON/Schema Validity ile en başarılı geçici prompt yöntemi oldu. Çarşamba günü bu yöntem üzerinden finansal doğrulama ve normalizasyon çalışmalarına devam edilecektir.
