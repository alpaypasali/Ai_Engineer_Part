# ClauseFinder TR
### Turkish Contract Intelligence & Source-Grounded RAG Assistant

> Yerel ve eğitim amaçlı GenAI prototipi · AI Engineer V5 / Hafta 9 · 7–13 Aralık 2026
>
> **Hukuki danışmanlık değildir.** Kaynak gösterimi doğru hukuki yorum garantisi vermez. Profesyonel karar desteği ve production kullanımı onaylanmamıştır.

## Project Overview

ClauseFinder TR, Türkçe sözleşme pasajları üzerinde doğal dilde soru sorulmasını, ilgili kaynakların bulunmasını ve bu kaynaklara dayalı cevap üretilmesini hedefleyen bir Retrieval Augmented Generation (RAG) uygulamasıdır. Projede veri hazırlamadan embedding, retrieval, structured output, citation validation, değerlendirme ve yerel arayüze kadar tüm temel katmanları geliştirdim. Model ağırlıkları eğitilmedi veya fine-tune edilmedi.

| Öne çıkan sonuç | Değer |
|---|---:|
| Bilgi tabanı | 272 kaynak parçası |
| Final Recall@5 | %84 (42/50) |
| Final tam cevap doğruluğu | %0 (0/3 sunulan cevap) |
| Yerel release smoke test | 3/3 |

## Business Problem

Sözleşmelerde bir yükümlülüğü, ödeme koşulunu veya istisnayı bulmak zaman alabilir. Genel amaçlı LLM'ler ilgili sözleşmeyi görmeden ikna edici fakat yanlış yanıtlar üretebilir. ClauseFinder, aranabilir bir bilgi tabanı ve doğrulanabilir alıntılarla bilgi erişimini kolaylaştırmayı amaçlar. Hukuki yorumun doğruluğunu garanti etmez; insan incelemesinin yerine geçmez. İş süresindeki tasarruf veya ticari fayda ölçülmemiştir.

## System Architecture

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

Offline aşamada corpus ve embedding'ler hazırlanır. Uygulama başlangıcında `load_rag_pipeline()` kayıtlı index'i ve modelleri hazırlar. Her soru `chat_callback()` üzerinden `answer_question()` fonksiyonuna aktarılır; `generation_chain.invoke()` ile LCEL generation çalışır. JSON/şema ve kaynak kontrolleri sonrasında final cevap `format_chat_response()` ile gösterilir. Geçersiz girdi veya kaynak bulunmaması erken çıkışa yol açabilir. Sohbet geçmişi modele gönderilmez. Gradio uygulamasında streaming, reranking, query rewriting veya semantic answer validation yoktur.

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

## Dataset

Kaynak: [newmindai/contract-retrieval](https://huggingface.co/datasets/newmindai/contract-retrieval).

Veri setinin 272 corpus parçası, 272 query ve 272 Qrels kaydı vardır. Her sorgu için bir etiketlenmiş pozitif kaynak bulunur; alternatif ilgili kaynaklar etiketlenmemiş olabilir. Sözleşme türü bazında development (Hasılat Paylaşım, 157), validation (Enerji Satış, 63) ve final test (Banka Hesap Rehni, 52) ayrımı yapıldı. Önceden manuel incelenen `6917a8679cfc188fb24d1132` ve `6917a80a9cfc188fb24d110d` kimlikleri final ölçümünden çıkarıldı; orijinal manifest 272 kayıt olarak korundu. Bazı final soru metinleri veri kalite incelemesinde görüldüğünden değerlendirme tamamen kör holdout değildir. Bütün corpus parçaları arama indeksinde kaldı; Qrels ve sorgular belge indeksine eklenmedi. Konfigürasyon validation ile seçildi ve final sonuçlarına göre yeniden optimize edilmedi.

Final retrieval 50/50 soruyu kapsar. Generation için final kümesinden seed 42 ile, retrieval skorlarından bağımsız seçilen beş soru değerlendirildi (5/50, %10). Manuel anlamsal metrikler yalnızca kullanıcıya sunulan üç cevabı kapsar; abstention kayıtları bu paydada yoktur.

Beklenen dataset revision: `5662aab425f5f6d093fa2fc278cb7eccee847d94`. Release konfigürasyonunda dataset ve revision alanları bulunmadığı için bu iki değer `UNVERIFIED` olarak kaydedildi. Veriler tam sözleşmeler değil, önceden parçalanmış metinlerdir.

## Technologies

| Teknoloji | Kullanım |
|---|---|
| Python, pandas, NumPy, matplotlib | Veri işleme, deney ve görselleştirme |
| Hugging Face Datasets / Transformers | Veri yükleme ve tokenization |
| PyTorch / Sentence Transformers / BGE-M3 | Dense embedding |
| FAISS | Vektör araması |
| LangChain / LCEL / ChatOllama | Prompt ve LLM orchestration |
| Pydantic | Structured output validation |
| Ollama / Qwen2.5-7B | Yerel generation |
| Gradio | Web tabanlı yerel sohbet arayüzü |

## Installation

Repository'yi klonladıktan sonra proje dizinine geçin. Python 3.10+ ve çalışan Ollama kurulumu gereklidir; kesin Python/kütüphane sürümleri sabitlenmemiştir.

```bash
git clone https://github.com/alpaypasali/Ai_Engineer_Part.git
cd Ai_Engineer_Part/Hafta-9/ClauseFinder
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
```

Ollama servisi çalışmıyorsa ayrı terminalde `ollama serve` başlatılabilir. BGE-M3 ve Qwen tokenizer dosyaları ilk çalıştırmada yerel cache'de yoksa Hugging Face üzerinden yüklenir. GPU varsa embedding için CUDA, aksi halde CPU kullanılır. `configs/retrieval_config.json`, `vector_store/index.faiss` ve `vector_store/index.pkl` bulunmalıdır. Pickle deserialization yalnızca projenin kendi güvenilir index dosyalarında kullanılmalıdır.

## Usage

```bash
python app.py
```

Terminalde verilen yerel adrese (genellikle `http://127.0.0.1:7860`) gidin. Uygulama `share=False` ile yerel çalışır. Sorular bağımsız yazılmalıdır; örneğin “Hasılat Paylaşım Sözleşmesinde yatırımın finansmanından hangi taraf sorumludur?”. Önceki mesajlar arayüzde gösterilir fakat retrieval veya LLM context'ine eklenmez. Kaynak metni her cevapta bağımsız olarak inceleyin.

## Chunking Experiments

| Configuration | Chunk Count | Validation Recall@5 | Validation MRR@5 |
|---|---:|---:|---:|
| Original | 272 | %100 | 0,889947 |
| 250 | 285 | %100 | 0,889947 |
| 500 | 273 | %100 | 0,889947 |
| 750 | 272 | %100 | 0,889947 |

260/272 kaynak 250 token veya daha kısadır. Dört konfigürasyon validation Recall@5 ve MRR@5 açısından eşittir. Daha az chunk üreten Original ve 750 eşit kaldığından yeniden parçalama yapmayan Original tercih edildi. Üç manuel development örneğinde evidence coverage Original/500/750 için 3/3, 250 için 2/3; parent coverage tümünde %100'dür. Sonuçlar yalnızca bu corpus ve örneklem için geçerlidir.

Deney grafiği: [Chunking comparison](figures/chunking_comparison.png) · [Salı raporu](reports/day_02_document_chunking.md). Grafiğin yerel dosya varlığı release kapsamındaki 21 kontrolün dışında kalmıştır.

## Retrieval Evaluation

| Metrik | Development | Validation | Final |
|---|---:|---:|---:|
| Query Count | 157 | 63 | 50 |
| Recall@1 | %75,80 | %80,95 | %54,00 |
| Recall@3 | %92,99 | %96,83 | %80,00 |
| Recall@5 | %96,82 | %100 | %84,00 |
| MRR@5 | 0,848301 | 0,889947 | 0,664667 |
| Missed Queries | 5 | 0 | 8 |

Recall@K etiketli kaynağın ilk K chunk içerisinde bulunmasını, MRR@5 ilk ilgili kaynağın ters sırasının ortalamasını ölçer. Tek etiketli kaynak nedeniyle Recall@K burada Hit Rate@K ile eşdeğerdir. Final Recall@5 = 42/50; validation ile final arasında 16 yüzde puan fark vardır. Farklı sözleşme türleri ve terminoloji olası açıklamalardır; kesin nedenler kanıtlanmamıştır. Pazar günü final tahmin dosyasından metrikler yeniden hesaplandı ve eşleşti; development/validation için kayıtlı özetler kullanıldı.

Deney grafiği: [Retrieval comparison](figures/retrieval_comparison.png) · [Çarşamba raporu](reports/day_03_embeddings_vector_store.md). Grafiğin fiziksel varlığı ayrıca doğrulanmadı.

## RAG Evaluation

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

| ID | Final Status | Anlamsal değerlendirme | Bulgular |
|---|---|---|---|
| Q1 | ANSWERED | INCORRECT | Olumsuz hüküm ters yorumlandı. |
| Q2 | INSUFFICIENT_EVIDENCE | NOT_APPLICABLE | Belirsiz soru, gold kaynak ilk beşte yok. |
| Q3 | UNVERIFIED_ANSWER | NOT_APPLICABLE | Bir geçersiz alıntı nedeniyle cevap engellendi. |
| Q4 | ANSWERED | PARTIAL | Sözleşmeler arası genelleme. |
| Q5 | ANSWERED | PARTIAL | Koşul ve istisnalar eksik. |

Beş RAG senaryosu 50 final sorusunun %10'udur. Bu örneklemin generation performansı tüm final kümeye genellenemez.

## Source Citation

Context içindeki kaynaklar K1–K5 olarak numaralandırılır. Pydantic cevap şemasını kontrol eder. Kaynak kimliği getirilen belgelerle eşleştirilir; alıntının metinde bulunup bulunmadığı yalnızca boşluk normalizasyonu ile kontrol edilir. Corpus ID, Chunk ID ve sözleşme türü modelin tahmini yerine gerçek document metadata'sından alınır. Bu denetim metinsel doğrulamadır; anlamsal entailment değildir.

## Abstention Policy

| Final Status | Davranış |
|---|---|
| `ANSWERED` | Cevap ve doğrulanmış alıntılar/metadata gösterilir. |
| `INSUFFICIENT_EVIDENCE` | Yeterli bilgi bulunamadığı belirtilir. |
| `UNVERIFIED_ANSWER` | Kaynak doğrulaması başarısız; cevap gösterilmez. |
| `INVALID_OUTPUT` | Geçersiz çıktı mesajı gösterilir. |
| `INVALID_INPUT` | Geçerli soru istenir. |

Similarity threshold yoktur. Yetersiz kanıt kararı kaynak yokluğu veya modelin yapılandırılmış kararıyla oluşabilir. Bilinmeyen status için mevcut `messages[status]` erişimi `KeyError` riski taşır; kontrollü fallback eklenmemiştir.

## Application Demo

Aşağıdaki görseller gerçek yerel uygulamadan alınmıştır; hazır model cevapları veya tasarım maketi değildir. Cuma ve Pazar smoke testlerinde iki development sorusuna kaynaklı cevap, bilgi tabanı dışındaki Python sorusuna yetersiz kanıt mesajı alınmıştır (her gün 3/3).

### Kaynaklı cevap
![Kaynaklı cevap](figures/chatbot_answer_demo.png)

### Kaynak metadata ve alıntı
![Kaynak gösterimi](figures/chatbot_source_citation_demo.png)

### Yetersiz kanıt
![Abstention](figures/chatbot_abstention_demo.png)

### Final arayüz — kullanım açıklaması ve örnek sorular
![Final arayüz](figures/chatbot_final_demo.png)

## Known Limitations

| Hata | Gözlem |
|---|---|
| Negation Error | Q1: itirazda bulunulmayacağı taahhüdünün tersine cevap verildi. |
| Ambiguous Query | Q2: hangi maddenin kastedildiği belirtilmedi; cevap verilmedi. |
| Unsupported Quote | Q3: dört alıntının biri belirtilen kaynakta bulunmadı; cevap engellendi. |
| Cross-Contract Generalization | Q4: farklı sözleşme türlerindeki hükümler birleştirilerek desteklenmeyen genelleme yapıldı. |
| Condition Omission | Q5: 3.2 maddesine tabi olma koşulu atlandı. |
| Exception Omission | Q5: sözleşme ve finans belgelerindeki istisnalar eksik aktarıldı. |
| Retrieval Failure | 50 final sorusunun sekizinde etiketlenmiş kaynak ilk beşte bulunmadı. |

- Veri seti küçük, üç sözleşme türüyle sınırlı ve tam sözleşme bağlamı yok. Qrels eksiksiz cevap referansı değildir.
- Tam semantik doğrulama ve kapsamlı hukuki değerlendirme yoktur. Final generation örneklemi küçüktür.
- Release dosya kontrolünde 19/21 artifact mevcut, `.gitignore` ve `reports/final_rag_predictions.jsonl` eksik. Reproducibility tablosu 24 PASS, 0 FAIL, 2 UNVERIFIED; bu tam yeniden üretilebilirlik garantisi değildir.
- Pazartesi–Cuma 25 otomatik testin başarılı olduğu raporlanmıştır. Pazar günü üç yeni hata testi hazırlanmış, çalıştırma sonuçları henüz paylaşılmamıştır. Bilinmeyen status için kaynak kodunda `KeyError` riski görülmektedir.
- Sürüm pinleme, üretim yük testi, güvenlik değerlendirmesi ve deployment yapılmamıştır. Final UX güncellemesinin ekran görüntüsü doğrulandı; güncellemeden sonra soru gönderme işlevi ayrıca doğrulanmadı.

## Project Structure

```text
ClauseFinder/
├── app.py
├── requirements.txt
├── README.md
├── configs/
│   └── retrieval_config.json
├── src/
│   └── rag_pipeline.py
├── data/                         # corpus ve chunk çıktıları
├── vector_store/
│   ├── index.faiss
│   └── index.pkl
├── notebooks/                    # veri hazırlama, deney ve release
│   ├── 02_document_chunking.ipynb
│   ├── 04_rag_chain_source_citation.ipynb
│   ├── 05_final_evaluation_chatbot.ipynb
│   └── 06_project_release.ipynb
├── figures/                      # deney ve demo görselleri
└── reports/
    ├── day_01_contract_data_analysis.md
    ├── day_02_document_chunking.md
    ├── day_03_embeddings_vector_store.md
    ├── day_04_rag_chain_source_citation.md
    ├── day_05_final_evaluation_chatbot.md
    ├── retrieval_metrics.csv
    ├── final_retrieval_predictions.jsonl
    ├── final_retrieval_metrics.csv
    ├── final_rag_evaluation.csv
    ├── final_rag_metrics.csv
    ├── chatbot_demo_results.csv
    ├── artifact_integrity.csv
    ├── reproducibility_check.csv
    ├── model_card.md
    └── week_09_final_review.md
```

Ağaç temel bileşenleri gösterir; tüm repository'nin bağımsız envanteri değildir. Eksik olduğu tespit edilen dosyalar mevcutmuş gibi listelenmemiştir. `final_test_results.csv` çalıştırma sonucuyla oluşması beklenen dosyadır; burada varlığı doğrulanmadı.

## Release Decision

| Kullanım amacı | Karar | Gerekçe |
|---|---|---|
| Eğitim projesi | APPROVED | Uçtan uca RAG geliştirme ve değerlendirme çalışması. |
| GitHub portföy projesi | APPROVED | Deneyler, kaynak kodu ve sınırlamalar belgelenebilir. |
| Yerel GenAI prototipi | APPROVED | Temel işlevler yerel demoda çalışıyor. |
| İnsan denetimli sözleşme bilgi erişimi | PROTOTYPE_ONLY | Her cevap orijinal kaynakla bağımsız olarak kontrol edilmeli. |
| Otomatik sözleşme analizi | REJECTED | Hukuki hüküm, koşul ve istisna yorumlama hataları mevcut. |
| Profesyonel hukuki karar desteği | REJECTED | Anlamsal güvenilirlik gösterilmedi. |
| Production Deployment | REJECTED | Kalite, hata yönetimi ve operasyonel güvenilirlik yeterli değil. |

Ayrıntılı değerlendirme: [Model Card](reports/model_card.md) · [Haftalık final teknik raporu](reports/week_09_final_review.md).

**Final statü: Local GenAI Prototype.** Final test sonuçlarına göre model, retrieval, prompt ve abstention policy değiştirilmedi. Pazar gününün tek değişikliği arayüzdeki stateless kullanım yönlendirmesi ve örnek sorulardır.
