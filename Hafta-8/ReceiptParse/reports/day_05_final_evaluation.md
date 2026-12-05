# ReceiptParse — Day 05: Final Evaluation & JSON CLI Application

**Program:** AI Engineer / GenAI Engineer V5 — Hafta 8  
**Proje:** ReceiptParse  
**Planlanan çalışma günü:** Cuma — 4 Aralık 2026  
**Çalışmanın tamamlandığı tarih:** 5 Aralık 2026  
**Notebook:** `notebooks/05_final_evaluation.ipynb`  
**Model:** Qwen2.5:7b (Ollama)  
**Araçlar:** LangChain, LangSmith, Pydantic, pandas, argparse

## 1. Günün amacı

Bugünkü amacım, hafta boyunca geliştirdiğim ReceiptParse uygulamasının bağımsız test belgeleri üzerindeki alan çıkarım performansını, yapısal geçerliliğini, finansal doğrulama davranışını ve insan incelemesi politikasını değerlendirmekti. Ayrıca uygulamayı notebook dışında terminalden kullanılabilir bir JSON CLI uygulamasına dönüştürdüm.

Final değerlendirmesinde yeni bir model eğitmedim, prompt optimizasyonu yapmadım ve sonuçlara göre extraction veya karar kurallarını değiştirmedim. Önceki deneylerde seçilen Few-Shot ve Full Text yaklaşımını kullandım. Memory, chunking ve source grounding kontrolleri final pipeline'a eklenmedi.

Günün temel bulgusu, **modelin geçerli ve doğru görünen bir çıktı üretmesiyle uygulamanın güvenilir biçimde otomatik karar verebilmesinin farklı problemler olduğudur.** Bu farkı alan doğruluğu, finansal kontroller ve insan incelemesi sonuçları üzerinden inceledim.

## 2. LangSmith ve Tracing

### 2.1. Observability ve tracing

LangChain, promptları, model çağrılarını ve çıktı işleme bileşenlerini birbirine bağlayan bir orkestrasyon aracıdır. LangSmith ise bu uygulamaların çalışmasını gözlemlemek, hata ayıklamak ve değerlendirmek için kullanılan bir platformdur. LangSmith kullanmak modelin ağırlıklarını veya extraction doğruluğunu kendiliğinden değiştirmez.

**Observability**, uygulamanın çalışma davranışını girdiler, çıktılar, süreler, token tüketimi ve hata bilgileri üzerinden anlayabilmeyi sağlar. **Tracing**, bir isteğin hangi işlem adımlarından geçtiğinin kaydedilmesidir. Trace bir isteğin bütün işlem ağacını, Run ise bu ağaçtaki tek bir bileşen çağrısını veya işlemi temsil eder. Bir Trace altında birden fazla Child Run bulunabilir.

LangServe ve LangSmith kavramlarını günün öğrenme kapsamına dahil ettim; ancak LangServe tabanlı bir API geliştirmedim. Uygulamayı terminal üzerinden çalıştırmaya odaklandım.

### 2.2. Bağlantı denemesi ve sonuçlar

LangSmith bağlantısı sırasında başlangıçta HTTP 403 Forbidden hatası aldım. API anahtarı, workspace, EU endpoint ve agent ayarları üzerinde denemeler yaptım. Yerel Ollama inference'ı bu sırada çalışmaya devam etti. Sonraki yapılandırmada Trace kaydı başarıyla platforma ulaştı; ilk 403 hatalarının kesin kök nedeni belirlenemedi.

Başarılı kayıt oluşturduğum `ReceiptParse` agent'ı yerine `default` agent altında göründü. Buna rağmen Trace ayrıntılarını inceleyebildiğim için tracing deneyinin sonucunu `SUCCESS` olarak kaydettim.

Bu denemede gerçek test belgeleri yerine temsili Chicken Burger fişi ve Coffee/Pizza Few-Shot örnekleri kullandım. API anahtarı rapora dahil edilmedi; bağlantı için ortam değişkenlerinden yararlandım. Final test başlamadan önce `LANGSMITH_TRACING=false` olarak ayarlandı ve notebook çıktısında doğrulandı.

İncelenen zincir:

```text
ReceiptParse Chain
├── ChatPromptTemplate
├── ChatOllama (qwen2.5:7b)
└── StrOutputParser
```

| Trace metriği | Gerçek sonuç |
|---|---:|
| Agent | default |
| Run Name | ReceiptParse Chain |
| Başarılı Trace | 1 |
| Başarısız kayıtlı Trace | 0 |
| Chain Latency | 2,68 sn |
| ChatOllama Latency | 2,67 sn |
| Toplam token | Yaklaşık 2011 |
| Child Run sayısı | 3 |
| Model çağrısı | 1 |
| Tool çağrısı | 0 |
| Panelde gösterilen maliyet | $0.00 |

Chain girdi alanları, örnekler, JSON şeması ve model çıktısı panelde görüldü. ChatOllama çağrısı görünür durumdaydı; iki diğer Child Run arayüzde gizliydi. Bunların ayrı ayrı detaylarının açıldığına ilişkin ek kayıt bulunmuyor. Modelin 2,67 saniyelik çağrısı toplam 2,68 saniyelik zincir süresinin yaklaşık %99,6'sını oluşturdu. Bu yalnızca tek çağrının yuvarlanmış ölçümlerine dayanan bir gözlemdir; genel performans benchmark'ı değildir. Panelde sıfır maliyet görünmesi yerel donanım ve enerji maliyetinin sıfır olduğu anlamına gelmez.

### 2.3. Offline ve Online Evaluation

Offline Evaluation, sabit bir veri setinde model çıktılarının önceden belirlenmiş referans ve metriklerle karşılaştırılmasıdır. Bugünkü 100 belgeli final test bu kapsamdadır. Online Evaluation ise gerçek kullanım sırasında üretilen çıktılardan kalite, hata ve güvenilirlik sinyallerinin elde edilmesidir. LangSmith panelinde Online Evaluator yapılandırmadım; gerçek kullanıcı trafiği üzerinde bir online değerlendirme yapılmadı.

## 3. Final test seti ve değerlendirme yöntemi

### 3.1. Veri seti ve deney bütünlüğü

| Parametre | Değer |
|---|---|
| Dataset | `naver-clova-ix/cord-v2` |
| Revision | `7f0115a4b758a71d6473b8d085751692da2fef98` |
| Final split | test |
| Final belge sayısı | 100 |
| Seed | 42 |
| Girdi | Reference transcription |

Development için 80 train belgesi, validation için 20 belge ayrılmıştı. Salı günü prompt karşılaştırmasında bu validation kümesinden 10 belge kullanıldı. Final testte ise orijinal 100 test belgesinin tamamı kullanıldı. Validation seti yöntem seçmek ve geliştirme kararları almak için kullanılabilir; final test seti seçilen yöntemi bağımsız olarak değerlendirmek için ayrılır. Final sonuçlarına göre tekrar prompt ayarlamak bu bağımsızlığı bozar.

Test belgelerinin sırası seed 42 ile karıştırıldı. Belge kimlikleri orijinal `meta.image_id` üzerinden oluşturuldu. `valid_line` içindeki kelimeler satırlara birleştirilerek model girdisi hazırlandı. Ground truth kayıtları ayrı tutuldu ve model çağrılarında referans cevaplar kullanılmadı. Bu deney bir OCR benchmark'ı değildir; görüntüden metin çıkarma hatalarını değil, referans metinden yapılandırılmış alan çıkarımını ölçer.

| Bütünlük kontrolü | Notebook sonucu |
|---|---:|
| Test belge sayısı | 100 |
| Benzersiz test ID | 100 |
| Development-test image hash overlap | 0 |
| Validation-test image hash overlap | 0 |
| Boş belge metni | 0 |
| Dataset revision eşleşmesi | True |
| LangSmith Tracing | false |

Image hash karşılaştırması boyut bilgisi ve RGB piksel verilerinden üretilen SHA-256 değerleriyle yapıldı. Sıfır çakışma raporlandı; ancak Pazartesi kullanılan hash kodunun tam kaynak haliyle bugün kullanılan kodun birebir eşitliği bağımsız olarak doğrulanmadı. Bu nedenle sıfır çakışma, algoritmaların aynı olması koşuluyla geçerlidir. Ayrıca bu yöntem değiştirilmiş veya görsel olarak benzer görüntüleri tespit etmeyi garanti etmez.

Hazırlanan veri dosyaları:

- `data/final_test_inputs.jsonl`: `document_id`, `document_text`
- `data/final_test_targets.jsonl`: `document_id`, `ground_truth`

### 3.2. Final pipeline konfigürasyonu

| Parametre | Değer |
|---|---|
| Model | `qwen2.5:7b` |
| Temperature | 0 |
| Seed | 42 |
| Context window | 4096 |
| Maximum output tokens | 1024 |
| Prompt yöntemi | Few-Shot |
| Few-Shot örnekleri (hedef konfigürasyon) | `train_281`, `train_33` |
| Şema | ReceiptParse v1.1 |
| Extraction Strategy | Full Text |

Model parametreleri notebook çıktısında doğrulandı. Final değerlendirmesi için temsili LangSmith örnekleri yerine orijinal development örneklerinin kullanılması esas alındı. Bununla birlikte final çağrıların prompt içeriği ve Few-Shot değişkenlerinin tam hali ayrıca kaydedilmiş bir konfigürasyon manifestiyle doğrulanmadı.

```text
Receipt Text → Few-Shot Prompt → ChatOllama
→ StrOutputParser → JSON Parsing → Monetary Normalization
→ Pydantic Validation → Financial Validation
→ Human Review Decision → Final Result
```

100 belge işlendi ve başarısız çıktılar dahil bütün sonuçlar `reports/final_test_predictions.jsonl` dosyasında tutuldu.

### 3.3. Alan bazlı değerlendirme protokolü

| CORD referans alanı | ReceiptParse alanı |
|---|---|
| `menu.nm` | `items.name` |
| `menu.cnt` | `items.quantity` |
| `menu.price` | `items.line_total` |
| `total.total_price` | `total` |

Ürünler sıra bazlı (positional matching) karşılaştırıldı; yalnızca ana `menu` kayıtları değerlendirildi. İç içe `sub` alanları ve tarih, vergi, para birimi, birim fiyat gibi diğer alanlar temel Micro-F1 hesabına dahil edilmedi. Ürün adlarında baştaki ve sondaki boşluklar temizlendi; sayısal değerler `Decimal` ile karşılaştırıldı.

Referansların sayı biçimleri kaynak metindeki gösterimlere göre incelendi. Virgül ve nokta ayırıcıları aynı anlama gelmediğinde otomatik tahmin yapılmadı. Tek biçimli kaynaklarda kaynakla eşleşen binlik gruplar, karışık biçimli belgelerde ise iki gösterimi de destekleyen değerler normalize edildi. Bu yaklaşımın tam rupiah/binlik gruplama varsayımı her belge için manuel olarak doğrulanmadı. Miktarlardaki `1 x` gibi açık gösterimler de sadeleştirildi.

Değerlendirme normalizasyonunda ilk uygulamanın bazı noktalı değerleri ondalık sayı olarak yorumladığı görüldü. Bu nedenle referans değerlendirme kodu düzeltildi; mevcut extraction pipeline'ının normalizasyon kuralları ve saklanan prediction değerleri değiştirilmedi. Prediction tarafında standart ondalık gösterim esas alındı; yanlış sayı biçimi içeren çıktılar kaynak bağlamına göre sonradan düzeltilmedi.

| Normalizasyon durumu | İlk | Nihai |
|---|---:|---:|
| Karşılaştırma satırı | 916 | 916 |
| VALID | 471 | 750 |
| MISSING | 104 | 104 |
| NOT_VERIFIABLE | 341 | 62 |

| Alan | VALID | MISSING | NOT_VERIFIABLE | Mevcut referans kapsamı |
|---|---:|---:|---:|---:|
| Name | 251 | 21 | 0 | %100 |
| Quantity | 207 | 52 | 13 | %94,09 |
| Line Total | 212 | 26 | 34 | %86,18 |
| Total | 80 | 5 | 15 | %84,21 |
| **Toplam** | **750** | **104** | **62** | **%92,36** |

Mevcut referans kapsamı = 750 / (750 + 62). `MISSING` satırları arasında gerçek eksik referans alanlarının yanında fazla tahmin edilen ürünler nedeniyle oluşturulan boş referans pozisyonları da bulunuyor. `NOT_VERIFIABLE` olan 62 alan karşılaştırma dışı bırakıldı. Bunların tamamı doğası gereği belirsiz değildir; `Rp 35.000` ve `x1` gibi mevcut normalizasyonun kapsamadığı ifadeler de vardır.

Karşılaştırma kuralları:

| Durum | TP | FP | FN |
|---|---:|---:|---:|
| Doğru alan | 1 | 0 | 0 |
| Yanlış veya yorumlanamayan tahmin, geçerli referans | 0 | 1 | 1 |
| Eksik tahmin, geçerli referans | 0 | 0 | 1 |
| Eksik referans, üretilmiş tahmin | 0 | 1 | 0 |
| Her iki taraf eksik veya referans NOT_VERIFIABLE | 0 | 0 | 0 |

Ham model cevapları final dosyasında saklanmadığı için JSON geçerli olsa da kullanılabilir prediction üretemeyen 10 belge ile JSON geçersiz olan 1 belgenin değerlendirilebilir referansları FN olarak sayıldı. Bu nedenle final Field Micro-F1, yalnızca ham LLM extraction yeteneğini değil, **pipeline'ın kullanılabilir çıktı üretme performansını** da yansıtır.

## 4. Final model performansı

### 4.1. Genel metrikler

| Metrik | Final Test (100) |
|---|---:|
| JSON Validity Rate | %99 |
| Schema Validity Rate | %89 |
| Total Exact Match | %71,25 |
| Item Name Exact Match | %79,28 |
| Quantity Exact Match | %83,57 |
| Line Total Exact Match | %58,02 |
| Field Precision | %75,82 |
| Field Recall | %73,60 |
| **Field Micro-F1** | **%74,70** |
| Human Review Rate | %66 |
| Mean Latency | 6,022792 sn |

| Alan | Değerlendirilebilir referans | Doğru | Yanlış veya eksik | Exact Match |
|---|---:|---:|---:|---:|
| Total | 80 | 57 | 23 | %71,25 |
| Item Name | 251 | 199 | 52 | %79,28 |
| Quantity | 207 | 173 | 34 | %83,57 |
| Line Total | 212 | 123 | 89 | %58,02 |
| **Toplam** | **750** | **552** | **198** | **%73,60** |

Total Exact Match %71,25, 100 belgenin tamamının değil, değerlendirilebilir 80 toplam referansının 57'sinin doğru çıkarıldığı anlamına gelir. Diğer 20 belgenin 15 toplam referansı normalize edilemedi, 5 toplam referansı eksikti.

### 4.2. Field Micro-F1 hesaplaması

| Alan karşılaştırma sayacı | Sonuç |
|---|---:|
| TP | 552 |
| FP | 176 |
| FN | 198 |

- Precision = TP / (TP + FP) = 552 / 728 = 0,758242
- Recall = TP / (TP + FN) = 552 / 750 = 0,736000
- Micro-F1 = 2TP / (2TP + FP + FN) = 1104 / 1478 = 0,746955

Field Micro-F1 tek başına yeterli değildir. Alanları ortak bir toplamda birleştirir; finansal açıdan kritik alanların önemini ayrı ağırlıklandırmaz. Örneğin miktar doğruluğu %83,57 iken satır tutarı doğruluğu %58,02'dir. Genel F1 skoru bu farkı tek başına göstermez. Yapısal geçerlilik, finansal alan doğruluğu, inceleme oranı ve işlem süresi birlikte değerlendirilmelidir.

## 5. Validation ve Final Test karşılaştırması

| Metrik | Validation Few-Shot (10) | Final Test (100) | Fark (yüzde puan) |
|---|---:|---:|---:|
| JSON Validity | %100 | %99 | -1,00 |
| Schema Validity | %100 | %89 | -11,00 |
| Total Exact Match | %100 | %71,25 | -28,75 |
| Item Name Exact Match | %95,65 | %79,28 | -16,37 |
| Line Total Exact Match | %91,30 | %58,02 | -33,29 |
| Field Micro-F1 | %96,20 | %74,70 | -21,51 |
| Mean Latency | 4,3096 sn | 6,0228 sn | Doğrudan karşılaştırılmadı |

Farklar yuvarlanmamış metriklerden hesaplanmıştır. En büyük gözlenen düşüş Line Total Exact Match alanındadır. Ancak farkların tamamı modelin genelleme kaybı olarak yorumlanamaz. Validation örneklemi küçüktü; final testte referans kapsamı farklı, başarısız pipeline çıktılarındaki ham cevaplara erişim yok ve latency ölçümü uçtan uca pipeline süresini kapsıyor. Salı günü validation sırasında okunabilir ancak şema geçersiz JSON'ları alan bazında değerlendirebilen bir protokol kullanılmıştı; final dosyası bu olanağı sağlamadı.

Final sonuçları daha geniş bir test örnekleminde uygulamanın karşılaştığı sorunları görünür hale getirdi. Bu sonuçlar üzerinden model veya prompt yeniden optimize edilmedi.

**Çıktı:** `reports/final_test_metrics.csv` için metrik tablosu notebook'ta oluşturuldu.

## 6. Inference süresi ve token tüketimi

| Performans metriği | Sonuç |
|---|---:|
| Total Documents | 100 |
| Successful Predictions (JSON ve şema geçerli) | 89 |
| Failed Predictions | 11 |
| Total Inference Time | 602,279220 sn |
| Mean Latency | 6,022792 sn |
| P95 Latency | 12,844973 sn |
| Mean Input Tokens | NOT_MEASURED |
| Mean Output Tokens | NOT_MEASURED |

100 belgenin ölçülen pipeline süreleri toplamı yaklaşık 10 dakika 2 saniyedir. P95, belgelerin yaklaşık %95'inin 12,84 saniye veya daha kısa sürede işlendiğini gösterir. Bu süreler model çağrısı ile parsing, normalizasyon ve doğrulama adımlarını kapsar; yalnızca LLM inference süresi değildir. Başarısız belge süreleri de hesaba dahildir.

Input token sayısı arttıkça modelin işlemesi gereken bağlam, output token sayısı arttıkça üretilecek metin miktarı artar. Bu genellikle gecikmeyi artırır; donanım, önbellek, quantization ve model mimarisi de süreyi etkiler. Final testte `StrOutputParser` üzerinden ham metin döndüren mevcut zincir kullanıldı ve token metadata bilgisi saklanmadı. Bu yüzden final belgeleri için token-latency ilişkisi ölçülemedi. Temsili LangSmith çağrısındaki yaklaşık 2011 token, final test ortalaması olarak kullanılamaz.

Paylaşılan 100 kayıtlı prediction dosyası incelendiğinde 100 süre kaydı, 89 kullanılabilir prediction ve sıfır dolu `raw_response`, `input_tokens`, `output_tokens` alanı bulundu. Ham cevabı korumaya yönelik değişiklik planlanmış olmasına rağmen kaydedilen dosyada bu veri yer almıyor. Bunun için final inference yeniden çalıştırılmadı.

## 7. Human Review sonuçları

| Metrik | Sonuç |
|---|---:|
| Total Documents | 100 |
| VALIDATED / İnsan incelemesine yönlendirilmeyen | 34 |
| REQUIRES_REVIEW | 66 |
| Human Review Rate | %66 |
| Financial PASS | 0 |
| Financial FAIL | 16 |
| Financial NOT_VERIFIABLE | 84 |

Human Review Rate = 66 / 100 = %66.

| Review Reason | Görülme sayısı |
|---|---:|
| INSUFFICIENT_INFORMATION | 40 |
| FINANCIAL_MISMATCH | 16 |
| INVALID_AMOUNT | 10 |
| MISSING_TOTAL | 1 |
| INVALID_JSON | 1 |

Bir belge birden fazla inceleme nedeni taşıyabilir. Bu nedenle inceleme nedenlerinin toplamı 68 iken incelemeye yönlendirilen benzersiz belge sayısı 66'dır.

Human Review Rate bir doğruluk metriği değil, operasyonel iş yükü ve karar politikası metriğidir. Yüksek oran daha fazla manuel inceleme gerektirebilir. Düşük oran ise otomatik kabul edilen belgelerin doğru olduğunu garanti etmez.

Bu deneyde 34 belge otomatik kabul edilmiş olsa da hiçbir belge bütün finansal kontroller bakımından `PASS` almamıştır. Karar politikası kritik kontrolleri esas aldığı için bazı `NOT_VERIFIABLE` durumlarının otomatik kabul edilmesine izin verir. Bu 34 belgenin tamamının hatalı olduğu anlamına gelmez; aynı şekilde tümünün güvenilir olduğu da söylenemez. `test_29` örneğinde doğru genel toplam ve geçerli şemaya rağmen ürün yapısı ve miktar hatası incelemeye yönlendirilmemiştir.

## 8. Hata analizi

Hata analizi için beş amaçlı örnek seçtim. Bu örnekler farklı hata türlerini açıklamak için kullanıldı; hata kategorilerinin tüm 100 belgedeki görülme oranlarını temsil eden rastgele bir örneklem değildir.

| Document ID | TP | FP | FN | Temel hata | Requires Review |
|---|---:|---:|---:|---|---|
| test_70 | 0 | 0 | 20 | INVALID_JSON | True |
| test_41 | 0 | 0 | 21 | INVALID_AMOUNT | True |
| test_85 | 22 | 12 | 12 | WRONG_NUMERIC_VALUE / NUMBER_FORMAT | True |
| test_99 | 4 | 18 | 0 | EXTRA_ITEM / SCHEMA_LIMITATION | True |
| test_29 | 10 | 15 | 9 | HIERARCHICAL_ITEM_ERROR / REVIEW_POLICY_LIMITATION | False |

### 8.1. test_70 — Invalid JSON

Uzun ve karmaşık fişte porsiyon bilgileri, alt ürünler ve farklı parasal gösterimler bulunuyor. Model çıktısı JSON olarak ayrıştırılamadı; 20 değerlendirilebilir referans FN olarak kaydedildi. Ham model cevabı bulunmadığından hatanın biçim, truncation veya başka bir nedenden kaynaklanıp kaynaklanmadığı belirlenemedi. Pipeline belgeyi doğru şekilde insan incelemesine yönlendirdi.

### 8.2. test_41 — Invalid Amount

Kaynakta `47619.00`, `30303.00` ve `365000.00` gibi ondalıklı parasal ifadeler bulunuyor. JSON ayrıştırması başarılı olmasına rağmen `INVALID_AMOUNT` nedeniyle kullanılabilir prediction elde edilmedi. 21 değerlendirilebilir alan FN olarak sayıldı. Ham cevap saklanmadığı için hatayı tetikleyen kesin değer belirlenemedi. Kaydedilmiş hata, doğrudan Pydantic yapısal hatası olarak değil, parasal normalizasyon aşamasındaki başarısızlık olarak raporlandı.

### 8.3. test_85 — Wrong Numeric Value ve Monetary Normalization

Model `Nasi Putih` için 30000 satır tutarını miktar 3 ile çarparak 90000; `Ayam Pop` için 40000 satır tutarını miktar 2 ile çarparak 80000 olarak ifade etti. Kaynağın binlik ayırıcı biçiminde yorumlandığında bu iki hata 100000 tutarında fazla ürün toplamı yaratır. Bu, satır toplamının birim fiyat olarak yeniden kullanılmasıyla uyumlu bir extraction hatasıdır.

Ayrıca çıktıdaki `7.000`, `28.500` ve `197.450` gibi ifadeler standart sayısal yorumda sırasıyla 7, 28,5 ve 197,45 iken kaynak bağlamında 7000, 28500 ve 197450 anlamına geliyor. Dolayısıyla aynı görünen metinler sayısal değerlendirmede eşleşmedi. 11 satır tutarı ve bir genel toplam olmak üzere 12 alan yanlış sayıldı; bunlardan ikisi ayrıca hatalı çarpım içeriyor. Pipeline `FINANCIAL_MISMATCH` ile incelemeye yönlendirdi.

### 8.4. test_99 — Extra Item, Rounding ve Payment Limitation

Referans bir ana ürün ve altı alt ürün içerirken model yedi ürünü düz bir liste halinde çıkardı. Altı ekstra ana ürünün üçer alanı nedeniyle 18 FP oluştu. Bu ürünler kaynakta mevcut olduğundan hallucination değil, hiyerarşi ve şema uyumsuzluğudur.

Kaynakta `PEMBULATAN` adıyla 2 birim yuvarlama bulunuyor: 68180 + 6818 + 2 = 75000. Mevcut şemada ayrı bir rounding alanı yok. Ayrıca nakit ödeme 0, nakit dışı ödeme 75000 olmasına rağmen ödeme şeması nakit dışı tutarı ayrı temsil etmiyor. Genel toplam doğru çıkarılmış olsa da finansal sonuç `FAIL` oldu. Ayrıntılı kontrol kayıtları bulunmadığından hangi kontrolün bu kararı tetiklediği kesinleştirilemedi.

### 8.5. test_29 — Hierarchical Item Extraction ve Review Policy

Referansta altı ana ürün var; model sekiz ana ürün çıkardı. `ABURA UDON SPICY` ve `:-KAKE UDON` referansta `BCA PROMO` alt ürünleri iken düz listeye eklendi. `:-KAKE UDON` miktarı da 1 yerine 0 çıktı. Bu iki alt ürün kaynakta mevcut olduğundan desteklenmeyen ürün üretimi olarak sınıflandırılmadı.

Sıra bazlı karşılaştırma, araya giren iki alt ürün nedeniyle sonraki doğru ürünlerin de yanlış pozisyonlarla karşılaştırılmasına yol açtı. Dolayısıyla 15 FP ve 9 FN, 24 bağımsız extraction hatası anlamına gelmez.

Subtotal 132636, tax 13264 ve total 145900 doğru çıkarıldı. Alt ürünlerin satır tutarı sıfır olduğu için toplam değişmedi. Buna rağmen ürün hiyerarşisi ve miktar hatası bulunuyordu. Finansal durum `NOT_VERIFIABLE` ve `requires_review=False` olarak döndü. Bu örnek, finansal tutarlılığın kaynak ve ürün düzeyindeki doğruluğu garanti etmediğini gösterdi.

**Çıktı:** `reports/final_error_analysis.csv` için beş belgeli hata tablosu hazırlandı. CSV dosyasının diske yazıldığı ayrıca doğrulanmadı.

## 9. JSON CLI uygulaması

Mevcut pipeline fonksiyonları notebook'tan `src/extraction.py` dosyasına aktarıldı. İlk denemelerde `predict.py` dosyasının yanlış dizinde olması `ModuleNotFoundError` hatasına, notebook içindeki aktarım kodunun doğrudan extraction modülüne yazılması ise `NameError` hatasına neden oldu. Dosya konumu düzeltildi ve mevcut fonksiyonlar yeniden dışa aktarıldı. Sonraki terminal denemelerinde JSON çıktısı başarıyla üretildi.

```text
ReceiptParse/
├── configs/
│   └── receipt_schema_v1_1.json
├── src/
│   ├── schemas.py
│   └── extraction.py
├── figures/
├── notebooks/
├── reports/
└── predict.py
```

CLI, terminal argümanları üzerinden çalışan Command Line Interface'dir. API ise yazılımların birbirleriyle iletişim kurması için tanımlanan arayüzdür; web API'si HTTP sunucusu üzerinden çalışabilir. Bugün HTTP servisi, FastAPI, Docker, veritabanı, UI veya deployment geliştirilmedi.

Uygulama `argparse` ile `--text` ve `--file` seçeneklerini destekleyecek şekilde hazırlandı. İki seçenek birbirini dışlar ve biri verilmelidir. Sonuç `json.dumps()` ile JSON biçiminde terminale yazılır. CLI demo için yeni extraction veya doğrulama algoritması tasarlanmadı.

### 9.1. Gerçek CLI demo sonuçları

**Senaryo 1 — Geçerli fiş**

```bash
python predict.py --text "CHICKEN BURGER 2 x 25000 SUBTOTAL 50000 TOTAL 50000"
```

Ürün adı, miktar 2, birim fiyat 25000, satır tutarı 50000, subtotal ve total 50000 doğru üretildi. Sonuç `VALIDATED`, `requires_review=false`, `json_valid=true`, `schema_valid=true`, `financial_status=NOT_VERIFIABLE` ve boş review nedenleri oldu. Eksik opsiyonel finansal alanlar nedeniyle tam finansal doğrulama sağlanmadı; kritik kontrollerin mevcut karar koşullarını karşılaması otomatik kabulü mümkün kıldı.

![CLI Valid Receipt](../figures/cli_valid_receipt.png)

**Senaryo 2 — Eksik finansal bilgi**

```bash
python predict.py --text "CHICKEN BURGER 2"
```

Ürün adı ve miktar çıkarıldı; eksik parasal alanlar `null` kaldı. Sonuç `REQUIRES_REVIEW`, JSON ve şema geçerli, finansal durum `NOT_VERIFIABLE` oldu. Review nedenleri `MISSING_TOTAL` ve `INSUFFICIENT_INFORMATION` olarak kaydedildi.

![CLI Missing Financial Information](../figures/cli_missing_information.png)

**Senaryo 3 — Boş metin**

```bash
python predict.py --text ""
```

Mevcut girdi kontrolü boş metni model çağrısı öncesinde reddetti. Sonuç `REQUIRES_REVIEW`, `data=null`, `json_valid=false`, `schema_valid=false` ve `INVALID_INPUT` oldu. Terminalin ürettiği hata nesnesinin kendisi geçerli JSON'dur; `json_valid=false` burada model çıktısının bulunmadığını ifade eder.

![CLI Empty Input](../figures/cli_empty_input.png)

| Demo | Sonuç |
|---|---|
| Geçerli metin | Beklenen davranış gözlendi |
| Eksik finansal bilgi | Beklenen davranış gözlendi |
| Boş metin | Beklenen davranış gözlendi |
| `--file receipt.txt` | Uygulandı, terminalde denenmedi |

Üç ekran görüntüsü README'de daha sonra kullanılmak üzere ayrı PNG dosyaları halinde hazırlandı. Görsel bağlantıları, dosyaların proje içindeki `figures/` dizinine yerleştirilmesini gerektirir.

## 10. Otomatik testler ve sistem sınırlamaları

### 10.1. Otomatik test durumu

Bu çalışma kapsamında Görev 7.1 için ayrı otomatik test paketi çalıştırılmadı. Önceki notebook kontrolleri ve manuel CLI demoları otomatik test olarak raporlanmadı.

| Planlanan test | Otomatik test durumu | Mevcut deneysel gözlem |
|---|---|---|
| Final Test Integrity | NOT_RUN | 100 belge ve 100 benzersiz ID |
| Data Leakage Test | NOT_RUN | Her iki hash kesişimi 0; algoritma eşitliği koşullu |
| Prediction Integrity | NOT_RUN | Dosyada 100 benzersiz sonuç, başarısızlar dahil |
| Metric Validity | NOT_RUN | Raporlanan oranlar [0,1] içinde; token metrikleri ölçülmedi |
| CLI Output Test | NOT_RUN | Üç manuel metin demosunda JSON çıktısı gözlendi |

`reports/day_05_test_results.csv` bu rapor kapsamında oluşturulmadı. Önceki günlerin eksik testleri de bu pakete eklenmedi.

### 10.2. Sistem sınırlamaları

| Sınırlama | Etkisi |
|---|---|
| Reference transcription | Gerçek OCR performansı ölçülmedi. |
| Referans normalizasyon kapsamı | 62 alan karşılaştırma dışında kaldı; tüm alanlar için eşit kapsam yok. |
| Ham model çıktısının eksikliği | Başarısız ayrıştırma ve normalizasyon hataları ayrıntılı incelenemiyor. |
| Final token metadata eksikliği | Token tüketimi ve latency ilişkisi ölçülemiyor. |
| Positional Matching | Araya giren veya eksik ürünler sonraki eşleşmeleri kaydırıyor. |
| Düz ürün şeması | Ana ürün-alt ürün ayrımı korunamıyor. |
| Parasal sayı biçimleri | Standartlaştırılmamış değerler finansal doğruluğu bozuyor. |
| Finansal şema kapsamı | Yuvarlama ve nakit dışı ödeme gibi bileşenler sınırlı temsil ediliyor. |
| Human Review politikası | Bazı hatalı belgeler otomatik kabul edilebiliyor. |
| Source Grounding | Önceki gün denendi; final pipeline'a entegre edilmedi. |
| Deney bütünlüğü | Hash algoritması eşitliği ve tam prompt konfigürasyonu bağımsız olarak doğrulanmadı. |
| CLI doğrulama | Dosya girdisi ve ayrı otomatik testler çalıştırılmadı. |

### 10.3. Model performansı ve uygulama güvenilirliği

Model performansı, referans alanlarının ne kadar doğru çıkarıldığını ifade eder. Uygulama güvenilirliği ise çıktının ayrıştırılabilir olması, şemaya uyması, finansal kontrollerden geçmesi, hatalı veya eksik durumda doğru karar verilmesi ve sonuçların geriye dönük incelenebilmesi gibi daha geniş gereklilikleri kapsar.

ReceiptParse final testte %99 JSON geçerliliği ve %89 şema geçerliliği elde etti; buna rağmen Field Micro-F1 %74,70, Line Total Exact Match %58,02 ve Human Review Rate %66 oldu. Finansal kontrollerde 16 belge `FAIL`, 84 belge `NOT_VERIFIABLE` sonuçlandı. `test_29` belgesi, otomatik kabulün doğru extraction garantisi olmadığını; `test_99` ise doğru genel toplamın mevcut finansal şema altında her zaman başarılı doğrulama üretmediğini gösterdi.

Bu nedenle ReceiptParse'i tam otonom finansal kayıt sistemi olarak değil, yapılandırılmış fiş bilgisi üreten ve gerektiğinde insan incelemesine yönlendiren bir prototip olarak değerlendiriyorum. CLI'nin başarıyla çalışması uygulamanın kullanılabilirliğinde bir ilerlemedir; üretim ortamına hazır olduğunu veya finansal açıdan güvenilir otomasyon sağladığını tek başına kanıtlamaz.

### 10.4. Günün çıktıları ve kapanış

| Çıktı | Durum |
|---|---|
| `notebooks/05_final_evaluation.ipynb` | Uygulamalar gerçekleştirildi |
| `data/final_test_inputs.jsonl` | Veri hazırlandı; dosya kaydı ayrıca doğrulanmadı |
| `data/final_test_targets.jsonl` | Veri hazırlandı; dosya kaydı ayrıca doğrulanmadı |
| `reports/final_test_predictions.jsonl` | 100 kayıt doğrulandı |
| `reports/final_test_metrics.csv` | Metrikler hesaplandı; dosya kaydı ayrıca doğrulanmadı |
| `reports/final_error_analysis.csv` | Beş örnek analiz edildi; dosya kaydı ayrıca doğrulanmadı |
| `src/extraction.py` | CLI üzerinden çalıştırıldı |
| `predict.py` | Üç manuel metin demosu başarılı |
| `figures/cli_*.png` | Üç demo görseli hazırlandı |
| `reports/day_05_test_results.csv` | NOT_RUN — oluşturulmadı |
| `reports/day_05_final_evaluation.md` | Teknik rapor tamamlandı |

Günün sonunda bağımsız test değerlendirmesi, LangSmith tracing denemesi, human review analizi ve terminal demosu tamamlandı. Otomatik testler bu raporun kapsamı dışında bırakıldı. Final test sonuçlarını değiştirmeden raporladım; belirlenen sınırlamalar sonraki geliştirmeler için teknik bulgu niteliğindedir.
