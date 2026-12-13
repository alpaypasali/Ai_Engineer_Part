# ClauseFinder TR — Hafta 9 Final Teknik Raporu

**Dönem:** 7–13 Aralık 2026 · **Program:** AI Engineer / GenAI Engineer V5

## 1. Projenin amacı

Türkçe sözleşme pasajlarında kaynak erişimi, kaynak temelli generation ve güvenilir olmayan yapısal çıktılarda cevap vermeme işlevlerini birleştiren yerel RAG prototipi geliştirmek. Model ağırlıklarını değiştirmeden hazır embedding ve LLM modelleri kullanıldı. Projenin amacı hukuki danışmanlık veya production deployment değil, uçtan uca GenAI mühendisliği ve dürüst değerlendirmedir.

## 2. Haftalık çalışmalar

| Gün | Çalışma | Sonuç |
|---|---|---|
| Pazartesi, 7 Aralık | Dataset ve Ground Truth | 272 corpus/query/Qrels; tür bazlı split ve referans bütünlüğü. [Rapor](day_01_contract_data_analysis.md) |
| Salı, 8 Aralık | Document Chunking | Original, 250, 500, 750; token ve kanıt bütünlüğü karşılaştırması. [Rapor](day_02_document_chunking.md) |
| Çarşamba, 9 Aralık | Embeddings ve Retrieval | BGE-M3, dört FAISS index, validation seçimi, Original index kaydı. [Rapor](day_03_embeddings_vector_store.md) |
| Perşembe, 10 Aralık | RAG Chain ve Source Citation | Türkçe prompt, JSON/Pydantic, citation doğrulama, abstention, streaming deneyi. [Rapor](day_04_rag_chain_source_citation.md) |
| Cuma, 11 Aralık | Final Evaluation ve Chatbot | 50 retrieval, 5 RAG senaryosu, Gradio ve üç demo. [Rapor](day_05_final_evaluation_chatbot.md) |
| Cumartesi, 12 Aralık | Atlandı | Ayrı eğitim görevi yapılmadı. |
| Pazar, 13 Aralık | Project Release | Artifact, reproducibility, metrik ve release incelemesi; üç hata testi hazırlandı; UX güncellendi ve dokümantasyon oluşturuldu. |

Gün adları çalışma planındaki görevleri ifade eder; uygulama çıktılarının tamamının belirtilen takvim günlerinde üretildiği iddia edilmemektedir.

## 3. Final sistem mimarisi

```mermaid
flowchart TD
    A[272 Türkçe sözleşme pasajı] --> B[Offline: Original + BGE-M3]
    B --> C[Kaydedilmiş FAISS IndexFlatIP]
    D[python app.py] --> E[BGE-M3, FAISS, tokenizer ve ChatOllama hazırlığı]
    C --> E
    E --> F[Gradio UI]
    F --> G[Callback / answer_question]
    G --> H[Girdi kontrolü ve Query Embedding]
    H --> I[FAISS Top-5]
    I --> J[Context Construction + Türkçe Prompt]
    J --> K[Context Budget + Qwen2.5-7B]
    K --> L[JSON Parsing + Pydantic]
    L --> M[Decision Policy / Citation ve Quote Validation]
    M --> N[ANSWERED + gerçek metadata]
    M --> O[Abstention veya geçersiz çıktı mesajı]
    N --> P[Markdown Formatting / Gradio]
    O --> P
```

`app.py` frontend ve callback'i, `src/rag_pipeline.py` backend'i içerir. Model initialization başlangıçta, query embedding/retrieval ve generation her geçerli soruda gerektiğinde yapılır. `answer_question()` gerçek uygulama akışıdır; LCEL `generation_chain.invoke()` generation kısmını yürütür. Önceden hazırlanan index tekrar yüklenir; corpus embedding'leri yeniden üretilmez. Arayüzde gösterilen kaynaklar doğrulama sonrası gerçek metadata ile eşleştirilir.

## 4. Seçilen model ve retrieval konfigürasyonu

| Parametre | Değer |
|---|---|
| Embedding | `BAAI/bge-m3` |
| Embedding Dimension | 1024 |
| Normalize Embeddings | True (L2) |
| Chunking | Original; chunk size = null, overlap = 0 |
| Vector Store | FAISS `IndexFlatIP`, 272 vektör |
| Similarity | Cosine via Inner Product |
| Top-K | 5 |
| LLM | Ollama `qwen2.5:7b` |
| Tokenizer | `Qwen/Qwen2.5-7B-Instruct` |
| Temperature / Seed | 0 / 42 |
| Context Window | 8192 token |
| Maximum Output Tokens | 1024 token |
| Similarity Threshold | None |
| LLM Memory | Disabled |

| Configuration | Chunk Count | Validation Recall@5 | Validation MRR@5 |
|---|---:|---:|---:|
| Original | 272 | %100 | 0,889947 |
| 250 | 285 | %100 | 0,889947 |
| 500 | 273 | %100 | 0,889947 |
| 750 | 272 | %100 | 0,889947 |

Validation metrikleri eşit olduğundan daha az chunk ve son eşitlikte Original önceliği kullanıldı. 260/272 pasaj zaten 250 token veya altında. Üç manuel evidence örneğinde Original, 500 ve 750 %100, 250 %66,67 tam kanıt kapsamasına sahipti; parent coverage tümünde %100. Bu sonuçlar yeniden chunking'in her zaman iyileştirme sağlamadığını gösterir. Fine-tuning yapılmadı.

## 5. Final performans sonuçları

Veri setinin 272 corpus parçası, 272 query ve 272 Qrels kaydı vardır. Her sorgu için bir etiketlenmiş pozitif kaynak bulunur; alternatif ilgili kaynaklar etiketlenmemiş olabilir. Sözleşme türü bazında development (Hasılat Paylaşım, 157), validation (Enerji Satış, 63) ve final test (Banka Hesap Rehni, 52) ayrımı yapıldı. Önceden manuel incelenen `6917a8679cfc188fb24d1132` ve `6917a80a9cfc188fb24d110d` kimlikleri final ölçümünden çıkarıldı; orijinal manifest 272 kayıt olarak korundu. Bazı final soru metinleri veri kalite incelemesinde görüldüğünden değerlendirme tamamen kör holdout değildir. Bütün corpus parçaları arama indeksinde kaldı; Qrels ve sorgular belge indeksine eklenmedi. Konfigürasyon validation ile seçildi ve final sonuçlarına göre yeniden optimize edilmedi.

Final retrieval 50/50 soruyu kapsar. Generation için final kümesinden seed 42 ile, retrieval skorlarından bağımsız seçilen beş soru değerlendirildi (5/50, %10). Manuel anlamsal metrikler yalnızca kullanıcıya sunulan üç cevabı kapsar; abstention kayıtları bu paydada yoktur.

| Metrik | Development | Validation | Final |
|---|---:|---:|---:|
| Query Count | 157 | 63 | 50 |
| Recall@1 | %75,80 | %80,95 | %54,00 |
| Recall@3 | %92,99 | %96,83 | %80,00 |
| Recall@5 | %96,82 | %100 | %84,00 |
| MRR@5 | 0,848301 | 0,889947 | 0,664667 |
| Missed Queries | 5 | 0 | 8 |

Final Recall@5 = 42/50 = %84. Validation ile fark 16 yüzde puan. Pazar günü kayıtlı tahminlerden final metrikleri aynı değerlerle yeniden hesaplandı; development/validation kayıtlı özetlerdir. Farklı sözleşme türleri olası domain shift kaynağıdır ancak tek başına nedensellik kanıtı değildir.

| Metrik | Pay / Payda | Sonuç |
|---|---:|---:|
| Answer Rate | 3/5 | %60 |
| JSON Validity | 5/5 | %100 |
| Schema Validity | 5/5 | %100 |
| Citation ID Validity | 8/8 | %100 |
| Quote Support Rate | 7/8 | %87,50 |
| Tam doğru cevap | 0/3 | %0 |
| Kısmen doğru cevap | 2/3 | %66,67 |
| Yanlış cevap | 1/3 | %33,33 |
| Tam Faithfulness | 0/3 | %0 |
| Tam Completeness | 0/3 | %0 |
| Abstention Appropriateness | 5/5 | %100 |
| Mean End-to-End Latency | 90,529948 sn / 5 | 18,106 sn |

JSON ve şema geçerliliği cevabın biçimini ölçer. Citation ID ve Quote Support metrikleri engellenen Q3 ham çıktısındaki dört alıntıyı da içerir. Tam doğruluk, sadakat ve eksiksizlik oranlarında yalnızca `CORRECT` sayılır; `PARTIAL` tam başarı değildir. Abstention Appropriateness, mevcut cevaplanabilirlik/yapısal karar protokolüne göre 5/5'tir; Q1 yanlış cevabının engellendiğini veya bütün hataların yakalandığını göstermez. Latency beş yerel sorgunun ortalamasıdır, üretim SLA'sı değildir.

## 6. RAG hata analizi

| Hata | Gözlem |
|---|---|
| Negation Error | Q1: itirazda bulunulmayacağı taahhüdünün tersine cevap verildi. |
| Ambiguous Query | Q2: hangi maddenin kastedildiği belirtilmedi; cevap verilmedi. |
| Unsupported Quote | Q3: dört alıntının biri belirtilen kaynakta bulunmadı; cevap engellendi. |
| Cross-Contract Generalization | Q4: farklı sözleşme türlerindeki hükümler birleştirilerek desteklenmeyen genelleme yapıldı. |
| Condition Omission | Q5: 3.2 maddesine tabi olma koşulu atlandı. |
| Exception Omission | Q5: sözleşme ve finans belgelerindeki istisnalar eksik aktarıldı. |
| Retrieval Failure | 50 final sorusunun sekizinde etiketlenmiş kaynak ilk beşte bulunmadı. |

Q1, Q4 ve Q5 kullanıcıya sunuldu; sırasıyla INCORRECT, PARTIAL, PARTIAL. Q2 yetersiz kanıt, Q3 geçersiz alıntı nedeniyle engellendi. Kaynak kimliği geçerliliği ve metinsel alıntı doğrulaması anlamın doğru aktarıldığını garanti etmez. Retrieval başarısı, generation başarısından ayrı değerlendirilmelidir.

## 7. Reproducibility sonuçları

| Kontrol | Sonuç |
|---|---|
| Artifact Integrity | 19 AVAILABLE, 0 EMPTY, 2 MISSING (21 toplam; %90,48 mevcut) |
| Configuration & Application Check | 24 PASS, 0 FAIL, 2 UNVERIFIED (26 toplam; %92,31 doğrulama kapsamı) |
| Release Smoke Test | 3/3: ANSWERED, ANSWERED, INSUFFICIENT_EVIDENCE |
| Cuma demo | 3/3 |

Eksik dosyalar: `.gitignore`, `reports/final_rag_predictions.jsonl`. Eksik ham kayıt tekrar üretilmedi; mevcut `final_rag_evaluation.csv` metrik incelemesinde kullanıldı. Dataset adı ve beklenen revision `5662aab425f5f6d093fa2fc278cb7eccee847d94` release konfigürasyonundan doğrulanamadı. `artifact_integrity.csv` ve `reproducibility_check.csv` oluşturuldu. Terminalden bağımsız başlatma kaydı ayrıca görülmedi; uygulama kontrol tablosu geliştiricinin çalıştırma sonucuna, model yükleme bilgisi çalışan pipeline'a dayanır. Bağımlılık sürümleri pinlenmediği ve iki bilgi eksik olduğu için tam reproducibility iddia edilmez.

## 8. Release hata testleri

Pazartesi–Cuma beşer otomatik testin (25 test) başarılı olduğu günlük raporlar ve geliştirici bildirimiyle kaydedildi. Bu testler Pazar günü yeniden çalıştırılmadı. Pazar gününün üç kontrollü testi gerçek LLM çağrısı gerektirmeden hazırlanmıştır:

| Test | Beklenen | Kaynak kodu incelemesine göre beklenti | Gerçek sonuç |
|---|---|---|---|
| Unexpected Response Status | Controlled failure | `messages[status]` bilinmeyen status için `KeyError` üretebilir; FAIL beklenir. | UNVERIFIED |
| Stateless Conversation Isolation | Same query input | Callback sadece güncel soruyu aktarır; PASS beklenir. | UNVERIFIED |
| Raw Output Exposure | No unverified output | Callback yalnızca final_response biçimlendirir; PASS beklenir. | UNVERIFIED |

`reports/final_test_results.csv` ve Pazar test çalıştırma çıktısı henüz paylaşılmadığı için kesin PASS/FAIL sayısı verilmemiştir. Bilinmeyen status riski düzeltilmedi; testleri başarılı göstermek için sistem değiştirilmedi. Cuma günü Prediction Integrity Test PASS olarak bildirilmiş olsa da Pazar dosya kontrolünde ham RAG JSONL bulunmamıştır; bu iki farklı zamana ait durumun nedeni doğrulanmamıştır.

## 9. Tek uygulama iyileştirmesi

`app.py` içindeki Markdown yönlendirmesi genişletildi. Her sorunun bağımsız olduğu, sözleşme türü ve hükmün açık belirtilmesi gerektiği anlatıldı; üç örnek soru eklendi. Hazır cevap, memory, query rewriting veya yeni model özelliği eklenmedi. Ekran görüntüsünde açıklama, üç soru ve mevcut giriş alanı görüldü. Güncelleme sonrası gönderme işlevi bu görüntüden ayrıca doğrulanamaz. Retrieval, prompt ve abstention policy değiştirilmedi.

![Final Gradio arayüzü](../figures/chatbot_final_demo.png)

## 10. Teknik öğrenimler

Haftalık 20 kontrol sorusu, ilgili uygulamalar kapsamında tekrar edildi. Temel öğrenimler:

- **RAG / Fine-Tuning:** RAG harici bilgi tabanını kullanarak parametric knowledge sınırlarını azaltır; fine-tuning model ağırlıklarını değiştirir. Corpus aranabilir metinleri, Queries soruları, Qrels ise ilgililik referanslarını taşır. Final referans pasajlarının corpus'ta olması tek başına leakage değildir; final etiketleriyle tuning yapmak değerlendirme bağımsızlığını bozar. (1–4)
- **Chunking:** Önceden parçalanmış metinleri tekrar bölmek kanıtı parçalayabilir. Original, eşit validation metrikleri ve daha az chunk nedeniyle seçildi. Parent Coverage kaynak temsilini, Evidence Coverage yeterli kanıtın tek chunk'ta korunmasını ölçer. (5, 6, 11)
- **Embeddings ve Retrieval:** Token sayısı giriş uzunluğu, embedding boyutu sabit vektör uzunluğudur. L2 normalize vektörlerde `cos(a,b) = a·b`; FAISS arama altyapısı, retriever ise belge getirme katmanıdır. Recall@5 bulunma oranını, MRR@5 ilk ilgili kaynağın sıralamasını ölçer. Validation ve final farklı tür/zorluk dağılımlarından etkilenebilir; yüksek similarity doğru cevap garantisi değildir. (7–10, 12, 13)
- **Generation ve Evaluation:** Citation Validity kaynak kimliğini, Faithfulness anlamsal sadakati ölçer. Q1'de gerçek alıntı olmasına rağmen olumsuzluk ters yorumlandı. Abstention yapısal hata ve desteklenmeyen alıntıları engeller ama anlamsal hataları her zaman yakalayamaz. Streaming ilk çıktı erişimini hızlandırabilir; Perşembe tek deneyinde invoke 6,557 sn, stream ilk boş olmayan parça 0,061 sn, toplam stream 6,094 sn idi. İlk parça gerçek model TTFT ölçümü değildir; toplam hız garantisi vermez. (14–17)
- **Application ve Release:** Chat History arayüz geçmişidir; LLM Memory geçmişi model girdisine taşır. Stateless RAG yalnızca güncel soruyu kullanır. Configuration Freeze final sonuçlarına göre tekrar optimizasyonu önler. Smoke test temel işlevleri doğrular; kapsamlı kalite veya production readiness kanıtı değildir. (18–20)

## 11. Sistem sınırlamaları

Küçük ve önceden parçalanmış corpus, tek pozitif Qrels, tamamen kör olmayan final kümesi ve %10 generation değerlendirme kapsamı genellenebilirliği sınırlar. Anlamsal cevap doğrulaması, hukuki uzman denetimi, similarity threshold, conversational memory ve Gradio streaming mevcut değildir. 0/3 tam doğru cevap ve gözlenen hukuki yorumlama hataları kritik sınırlamalardır. Bilinmeyen status fallback'i yoktur. Üretim ölçeğinde yük testi, güvenlik, deployment ve sürüm pinleme yapılmamıştır. Eksik artifact'lar ve doğrulanmamış release hata testi sonuçları şeffaf biçimde korunmuştur.

## 12. Release kararı

| Kullanım amacı | Karar | Gerekçe |
|---|---|---|
| Eğitim projesi | APPROVED | Uçtan uca RAG geliştirme ve değerlendirme çalışması. |
| GitHub portföy projesi | APPROVED | Deneyler, kaynak kodu ve sınırlamalar belgelenebilir. |
| Yerel GenAI prototipi | APPROVED | Temel işlevler yerel demoda çalışıyor. |
| İnsan denetimli sözleşme bilgi erişimi | PROTOTYPE_ONLY | Her cevap orijinal kaynakla bağımsız olarak kontrol edilmeli. |
| Otomatik sözleşme analizi | REJECTED | Hukuki hüküm, koşul ve istisna yorumlama hataları mevcut. |
| Profesyonel hukuki karar desteği | REJECTED | Anlamsal güvenilirlik gösterilmedi. |
| Production Deployment | REJECTED | Kalite, hata yönetimi ve operasyonel güvenilirlik yeterli değil. |

**Sonuç:** ClauseFinder TR çalışan bir yerel GenAI prototipidir. Eğitim ve portföy için uygun, profesyonel hukuki karar desteği ve production deployment için uygun değildir. Final test sonuçları kullanılarak sistem yeniden optimize edilmedi; yalnızca Pazar gününe ait kullanıcı yönlendirmesi eklendi. Bu rapor ve [Model Card](model_card.md) sistemin gerçek kapsamını belgelemektedir.
