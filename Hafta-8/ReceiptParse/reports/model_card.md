# ReceiptParse — Model Card

**Tarih:** 6 Aralık 2026 · **Release:** Local Educational Prototype

## Model Information

| Özellik | Değer |
|---|---|
| Model | Qwen2.5-7B-Instruct (`qwen2.5:7b`) |
| Çalıştırma | Yerel Ollama, LangChain ChatOllama |
| Uyarlama | Prompt Engineering, Few-Shot |
| Fine-tuning | Gerçekleştirilmedi; model ağırlıkları değiştirilmedi |
| Output Schema | ReceiptDocument V1.1 |

Model ağırlıklarının tam digest bilgisi ve release ortamındaki quantization ayrıca doğrulanmamıştır.

## Inference Configuration

| Parametre | Gerçek release ayarı |
|---|---|
| Temperature | 0 |
| Seed | 42 |
| Context Window | 4096 token |
| Maximum Output Tokens | 1024 |
| Extraction Strategy | Full Text |
| Few-Shot Examples | COFFEE (1 × 15000 → 15000), PIZZA (2 × 35000 → 70000) |
| LCEL | ChatPromptTemplate → ChatOllama → StrOutputParser |
| Memory / Chunking / Source Grounding | Final pipeline'da aktif değil |
| LangSmith Tracing | Kapalı |

Release kaynak kodunda iki temsili örnek 6 Aralık'ta doğrulandı. Cuma final notebook kodu da bu örnekleri gösterirken salı validation deneyinde `train_281` ve `train_33` kullanılmıştır. Tam final çağrı prompt kayıtları bulunmadığından çalışma anındaki konfigürasyon kesin olarak yeniden doğrulanamamıştır. Final metrikler kaydedilmiş cuma deneyine aittir; release sürümünde yeniden ölçülmemiştir. Sabit seed ve temperature tek başına tüm ortamlarda birebir deterministik çıktı garantilemez.

## Intended Use

Referans fiş metinlerinden ürün ve finansal alanların JSON olarak çıkarılması, şema/finansal tutarlılık kontrolleri ve insan incelemesine yönlendirme. Yerel CLI demosu, eğitim ve araştırma amaçlı prototipleme için uygundur. Otomatik muhasebe kaydı, vergi hesaplama, ödeme veya gerçek finansal onay amacıyla kullanılmamalıdır.

## Dataset

CORD-v2 (`naver-clova-ix/cord-v2`), revision `7f0115a4b758a71d6473b8d085751692da2fef98`. Development: 80, validation: 20 (prompt deneyinde 10), bağımsız test: 100. Model yalnızca referans transkripsiyon alır; ground truth ayrı tutulmuştur. Görüntüden OCR başarımı ölçülmemiştir. Hash overlap 0 olarak raporlanmış, günler arası hash yöntemi eşdeğerliği bağımsız doğrulanmamıştır.

## Evaluation

| Final metrik | Sonuç |
|---|---:|
| JSON / Schema Validity | %99 / %89 |
| Total Exact Match | %71,25 (57/80) |
| Item Name / Quantity Exact Match | %79,28 / %83,57 |
| Line Total Exact Match | %58,02 |
| Precision / Recall / Micro-F1 | %75,82 / %73,60 / %74,70 |
| Human Review Rate | %66 |
| Financial PASS / FAIL / NOT_VERIFIABLE | 0 / 16 / 84 |
| Mean / P95 Latency | 6,02 / 12,84 sn |

100 kayıt korunmuştur. 750 değerlendirilebilir referans üzerinden TP=552, FP=176, FN=198 elde edilmiştir. 62 referans normalizasyon dışı, 104 karşılaştırma satırı eksik referans durumundadır. Genel toplam için 15 belirsiz, 5 eksik referans olduğundan %71,25 yalnızca 80 değerlendirilebilir belgeyi temsil eder. Sıra bazlı ana ürün eşleştirme kullanılmıştır; alt ürünler ve opsiyonel alanlar F1 kapsamı dışındadır. Başarısız pipeline çıktılarında geçerli referanslar FN sayılmıştır. Ham cevap ve final token değerleri mevcut değildir. Salı validation F1 (%96,20) ile farkın tamamı genellemeye bağlanamaz; prompt örnekleri ve değerlendirme kapsamı farklıdır.

## Known Limitations

Parasal sayı formatları, birim fiyat/satır toplamı ayrımı, ürün hiyerarşisi, yuvarlama ve nakit dışı ödeme alanları hatalara neden olabilir. Geçerli JSON veya şema, doğru kaynak eşleştirmesini garanti etmez. Source Grounding deneysel olup final pipeline'da çalışmaz. Final test normalizasyon protokolü değerlendirme sırasında düzeltilmiştir; tam kapsamlı production testleri yapılmamıştır.

## Risk Assessment

Yanlış tutar, eksik veya fazla ürün ve hatalı otomatik kabul finansal kayıtlarda yanlışlığa yol açabilir. `test_29` ürün hiyerarşisi hatasına rağmen `VALIDATED` sonucunu almıştır. 34 otomatik kabul edilen belgeye rağmen 100 test belgesinin hiçbirinde tam Financial PASS raporlanmamıştır. Bu veriler otomatik finansal karar için yeterli güvence sağlamaz.

## Human Oversight

`REQUIRES_REVIEW` ve `review_reasons` karar desteği sağlar. İnsan incelemesi ihtiyacı yalnızca bu bayrakla sınırlanmamalıdır; otomatik kabul edilen çıktılar da gerçek kullanım öncesi kaynak metinle karşılaştırılmalıdır. Human Review Rate bir operasyonel yönlendirme oranıdır, doğruluk metriği değildir.

## Release Decision

Eğitim, GitHub portföyü ve yerel prototip: **APPROVED**. İnsan denetimli bilgi çıkarımı: **PROTOTYPE ONLY**. Tam otomatik muhasebe ve production deployment: **REJECTED**. Üç release hata testi başarılıdır; bu sonuçlar genel güvenilirlik sertifikası değildir.

İlgili raporlar: [Final Evaluation](day_05_final_evaluation.md) · [Final Metrics](final_test_metrics.csv) · [Haftalık final rapor](week_08_final_review.md).
