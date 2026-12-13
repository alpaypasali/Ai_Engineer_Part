# ClauseFinder TR — Model Card

**Tarih:** 13 Aralık 2026 · **Kapsam:** Hafta 9, yerel RAG prototipi

## 1. Model Information

Bu kart tek bir eğitilmiş modele değil, iki hazır modelden oluşan RAG sistemine ilişkindir. `BAAI/bge-m3` metin ve sorgu embedding'lerini üretir; Ollama üzerinden `qwen2.5:7b` getirilen kaynaklara dayanarak Türkçe JSON cevap üretir. Fine-tuning veya model ağırlığı eğitimi yapılmadı. Qwen tokenizer context bütçesini kontrol etmek için kullanılır. FAISS, LangChain, Pydantic ve Gradio sistemin diğer bileşenleridir.

## 2. Model Configuration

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

`load_rag_pipeline()` başlangıçta modelleri ve index'i hazırlar. Her soru için query embedding ve retrieval yapılır. Seed 42 ve temperature 0 kullanılsa da donanım, kütüphane sürümleri ve model çalışma ortamı nedeniyle birebir çıktı tekrarı garanti edilmez. Model artifact hash'leri ve bağımlılık sürümleri sabitlenmemiştir.

## 3. Intended Use

Türkçe sözleşme pasajlarında bilgi arama, kaynaklı soru-cevap eğitimi, RAG değerlendirme ve yerel portföy demosu. İnsan denetiminde deneysel kaynak erişimi mümkündür; cevabı ve alıntıyı orijinal bağlamla karşılaştırmak gerekir.

## 4. Out-of-Scope Use

Profesyonel hukuki karar desteği, otomatik sözleşme analizi, bağlayıcı hukuki yorum, risk değerlendirmesinin otomatikleştirilmesi ve production deployment. Mevcut corpus dışında güncel hukuk veya mevzuat bilgisi sağladığı varsayılmamalıdır.

## 5. Dataset

[newmindai/contract-retrieval](https://huggingface.co/datasets/newmindai/contract-retrieval): 272 kaynak, 272 soru ve 272 Qrels. Hasılat Paylaşım (157), Enerji Satış (63), Banka Hesap Rehni (52). Beklenen revision `5662aab425f5f6d093fa2fc278cb7eccee847d94` olup release konfigürasyonunda dataset adı ve revision doğrulanamadı (`UNVERIFIED`). Veri önceden parçalanmıştır; benzersiz tam sözleşme kimliği ve tüm hukuki bağlam mevcut değildir. Hazır cevap ground truth'u yoktur; manuel inceleme referans pasajları kullanır.

## 6. Evaluation Protocol

Veri setinin 272 corpus parçası, 272 query ve 272 Qrels kaydı vardır. Her sorgu için bir etiketlenmiş pozitif kaynak bulunur; alternatif ilgili kaynaklar etiketlenmemiş olabilir. Sözleşme türü bazında development (Hasılat Paylaşım, 157), validation (Enerji Satış, 63) ve final test (Banka Hesap Rehni, 52) ayrımı yapıldı. Önceden manuel incelenen `6917a8679cfc188fb24d1132` ve `6917a80a9cfc188fb24d110d` kimlikleri final ölçümünden çıkarıldı; orijinal manifest 272 kayıt olarak korundu. Bazı final soru metinleri veri kalite incelemesinde görüldüğünden değerlendirme tamamen kör holdout değildir. Bütün corpus parçaları arama indeksinde kaldı; Qrels ve sorgular belge indeksine eklenmedi. Konfigürasyon validation ile seçildi ve final sonuçlarına göre yeniden optimize edilmedi.

Final retrieval 50/50 soruyu kapsar. Generation için final kümesinden seed 42 ile, retrieval skorlarından bağımsız seçilen beş soru değerlendirildi (5/50, %10). Manuel anlamsal metrikler yalnızca kullanıcıya sunulan üç cevabı kapsar; abstention kayıtları bu paydada yoktur.

Pazar günü final retrieval tahminlerinden ve mevcut RAG değerlendirme CSV'sinden metrikler tekrar hesaplandı. Ham RAG tahmin JSONL'si eksik olduğundan bu dosya üzerinden bağımsız denetim yapılamadı. RAG sonuçlarında hem yapısal hem manuel anlamsal metrikler raporlandı. Final verisiyle yeni parametre seçimi yapılmadı.

## 7. Retrieval Performance

| Metrik | Development | Validation | Final |
|---|---:|---:|---:|
| Query Count | 157 | 63 | 50 |
| Recall@1 | %75,80 | %80,95 | %54,00 |
| Recall@3 | %92,99 | %96,83 | %80,00 |
| Recall@5 | %96,82 | %100 | %84,00 |
| MRR@5 | 0,848301 | 0,889947 | 0,664667 |
| Missed Queries | 5 | 0 | 8 |

Recall@5 42/50; validation-final farkı 16 yüzde puandır. Tek pozitif etiket, başka uygun pasajların bulunamayacağı anlamına gelmez. MRR@5 ilk etiketli kaynağın sırasını değerlendirir; bulunamayan sorgu sıfır katkı yapar. Bu metrikler cevap doğruluğunu ölçmez.

## 8. Generation Performance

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

Üç cevapta iki PARTIAL, bir INCORRECT; iki abstention için anlamsal cevap metrikleri NOT_APPLICABLE. Tam faithfulness ve completeness de aynı dağılıma sahiptir. Örneklem küçük olduğundan genelleme yapılamaz.

## 9. Known Failure Modes

| Hata | Gözlem |
|---|---|
| Negation Error | Q1: itirazda bulunulmayacağı taahhüdünün tersine cevap verildi. |
| Ambiguous Query | Q2: hangi maddenin kastedildiği belirtilmedi; cevap verilmedi. |
| Unsupported Quote | Q3: dört alıntının biri belirtilen kaynakta bulunmadı; cevap engellendi. |
| Cross-Contract Generalization | Q4: farklı sözleşme türlerindeki hükümler birleştirilerek desteklenmeyen genelleme yapıldı. |
| Condition Omission | Q5: 3.2 maddesine tabi olma koşulu atlandı. |
| Exception Omission | Q5: sözleşme ve finans belgelerindeki istisnalar eksik aktarıldı. |
| Retrieval Failure | 50 final sorusunun sekizinde etiketlenmiş kaynak ilk beşte bulunmadı. |

Condition Omission ve Exception Omission aynı Q5 kaydındaki birleşik hata kategorisinin iki bileşenidir; bağımsız vaka sayıları olarak yorumlanmamalıdır. Q2 ve Q3 kontrollü abstention örnekleridir, kullanıcıya yanlış cevap sunulmamıştır. Q1 doğrulanmış alıntının yanlış yorumlanabildiğini gösterir. Bilinmeyen status için arayüzde `messages[status]` erişimi kontrollü fallback olmadan `KeyError` üretebilir; bu kaynak incelemesi bulgusudur, Pazar release hata testi çıktısı henüz doğrulanmamıştır.

## 10. Human Oversight

İnsan değerlendirici sözleşme türünü, corpus ve chunk kimliğini, alıntıyı ve cevabın koşul/istisnalar dahil tüm anlamını karşılaştırmalıdır. Doğrulanmış alıntı hukuki doğruluk garantisi değildir. Yanlış veya eksik cevaplar karar süreçlerine aktarılmamalıdır. Sistem kullanıcı geçmişini model context'ine taşımaz, similarity threshold veya anlamsal cevap kontrolü uygulamaz. Gerçek kullanımda güvenilir bir uzman incelemesinin yerine geçmez.

## 11. Release Decision

| Kullanım amacı | Karar | Gerekçe |
|---|---|---|
| Eğitim projesi | APPROVED | Uçtan uca RAG geliştirme ve değerlendirme çalışması. |
| GitHub portföy projesi | APPROVED | Deneyler, kaynak kodu ve sınırlamalar belgelenebilir. |
| Yerel GenAI prototipi | APPROVED | Temel işlevler yerel demoda çalışıyor. |
| İnsan denetimli sözleşme bilgi erişimi | PROTOTYPE_ONLY | Her cevap orijinal kaynakla bağımsız olarak kontrol edilmeli. |
| Otomatik sözleşme analizi | REJECTED | Hukuki hüküm, koşul ve istisna yorumlama hataları mevcut. |
| Profesyonel hukuki karar desteği | REJECTED | Anlamsal güvenilirlik gösterilmedi. |
| Production Deployment | REJECTED | Kalite, hata yönetimi ve operasyonel güvenilirlik yeterli değil. |

**Release kapsamı:** Eğitim ve portföy için yerel prototip. 19/21 artifact mevcut; iki dosya eksik. 26 reproducibility kontrolünde 24 PASS, iki UNVERIFIED, sıfır FAIL kaydedildi. Üç release smoke senaryosu başarılıdır; bu sonuçlar tam yeniden üretilebilirlik veya üretim kalitesini garanti etmez. Pazar release hata testlerinin çalıştırma sonuçları paylaşılmadı. Nihai karar: **Production REJECTED**.

İlgili belgeler: [README](../README.md), [Cuma teknik raporu](day_05_final_evaluation_chatbot.md), [Haftalık final raporu](week_09_final_review.md).
