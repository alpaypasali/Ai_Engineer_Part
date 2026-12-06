# ReceiptParse — LLM-Powered Intelligent Receipt Processing

**Document AI · Local LLM Inference · Structured Extraction · Financial Validation · Human Review**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white) ![LangChain](https://img.shields.io/badge/LangChain-LCEL-1C3C3C) ![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5%3A7B-black) ![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063) ![Release](https://img.shields.io/badge/Release-Local%20Prototype-blue)

> **Proje durumu:** Eğitim ve GitHub portföyü için tamamlanmış yerel GenAI prototipi. Production deployment ve tam otomatik muhasebe için onaylanmamıştır.

| Final değerlendirme | Field Micro-F1 | JSON / Schema Validity | Human Review | Release hata testleri |
| :---: | :---: | :---: | :---: | :---: |
| 100 belge | **%74,70** | %99 / %89 | %66 | 3/3 PASS |

## Project Overview

ReceiptParse, fiş transkripsiyonlarını yerel bir büyük dil modeliyle (LLM) yapılandırılmış JSON verisine dönüştüren bir bilgi çıkarımı uygulamasıdır. Ürün adı, miktar, birim fiyat, satır tutarı, ara toplam, vergi, servis ücreti, indirim, genel toplam ve şemada tanımlı ödeme bilgileri çıkarılır. Kaynakta bulunmayan bilgiler için `null` kullanılması hedeflenir.

Proje yalnızca model çıktısı üretmekle kalmaz; parasal normalizasyon, veri şeması doğrulaması, finansal tutarlılık kontrolleri ve insan incelemesi kararını tek bir pipeline içinde birleştirir. Notebook dışında JSON CLI olarak çalışabilir.

AI Engineer / GenAI Engineer V5 programının 8. haftasında geliştirilmiştir (30 Kasım–6 Aralık 2026). Model ağırlıkları değiştirilmemiş, fine-tuning yapılmamıştır.

## Business Problem

Fişlerin manuel olarak yapılandırılmış sistemlere aktarılması zaman alır. Ürünlerin farklı biçimlerde yazılması, binlik ayırıcılar, eksik alanlar, indirimler ve ürün-fiyat ilişkileri otomatik veri çıkarımını zorlaştırır. Geçerli JSON üreten bir model dahi yanlış finansal kayıt oluşturabilir.

ReceiptParse bu problemi yerel LLM ile bilgi çıkarımı, deterministik doğrulama ve insan denetimi yaklaşımıyla ele alır. Hedefi muhasebe kayıtlarını otomatik onaylamak değil, incelenebilir yapılandırılmış sonuçlar üretmektir. Bu çalışmada gerçek iş gücü tasarrufu veya ticari performans ölçülmemiştir.

## System Architecture

```mermaid
flowchart TD
    A[Receipt Text / Text File] --> B[JSON CLI: predict.py]
    B --> C[Input Validation]
    C --> D[Few-Shot Prompt Template]
    D --> E[Qwen2.5-7B via Ollama]
    E --> F[StrOutputParser + JSON Parsing]
    F --> G[Monetary Normalization]
    G --> H[Pydantic Validation]
    H --> I[Financial Validation]
    I --> J[Decision Policy]
    J --> K[VALIDATED]
    J --> L[REQUIRES_REVIEW]
```

Bu diyagram normal işlem akışını gösterir. Boş girdi, dosya okuma hatası, JSON ayrıştırma veya normalizasyon hatası gibi durumlarda pipeline ilgili aşamada kontrollü inceleme sonucu döndürebilir.

| Katman | Sorumluluk |
|---|---|
| `predict.py` | `argparse` ile metin/dosya girdisi, dosya hata yönetimi ve JSON serialization |
| `src/extraction.py` | Few-Shot LCEL chain, model çağrısı, çıktı işleme ve karar mekanizması |
| `src/schemas.py` | `ReceiptItem`, `PaymentDetails`, `ReceiptDocument` Pydantic modelleri |
| `configs/receipt_schema_v1_1.json` | Modele verilen JSON Schema sözleşmesi |
| Financial Validation | Miktar × birim fiyat, satır toplamları, ara toplam, genel toplam ve ödeme ilişkilerinin uygun olduğunda kontrolü |
| Decision Policy | `VALIDATED` veya `REQUIRES_REVIEW` kararı ve inceleme nedenleri |

`VALIDATED` otomatik kabul kararını ifade eder; finansal doğruluk garantisi değildir. Financial Validation sonucu ayrıca `PASS`, `FAIL` veya `NOT_VERIFIABLE` olarak raporlanır.

**Final pipeline konfigürasyonu**

| Parametre | Değer |
|---|---|
| Model | Qwen2.5-7B-Instruct (`qwen2.5:7b`) |
| Inference | Yerel Ollama |
| Temperature / Seed | 0 / 42 |
| Context Window / Max Output | 4096 / 1024 token |
| Extraction | Full Text, belge başına tek chain çağrısı |
| Prompt | Few-Shot, iki örnek |
| LCEL | `ChatPromptTemplate → ChatOllama → StrOutputParser` |
| Schema | V1.1 |
| Message History / Tracing | Kapalı |

Kaynak kodda bulunan gerçek Few-Shot örnekleri:

| Örnek | Ürün | Miktar | Birim fiyat | Satır / Genel toplam |
|---|---|---:|---:|---:|
| 1 | COFFEE | 1 | 15000 | 15000 |
| 2 | PIZZA | 2 | 35000 | 70000 |

Salı günü yapılan prompt deneyinde `train_281` ve `train_33` kullanılmıştır. Cuma günü LangSmith için hazırlanan temsili örneklerin final notebook kodunda kaldığı görülmüş; pazar günü release kaynak kodunda COFFEE/PIZZA doğrulanmıştır. Final çağrıların tam prompt kayıtları mevcut olmadığından çalışma anındaki konfigürasyon bağımsız olarak doğrulanamamıştır. Bu fark saklanmamış ve final test tekrar çalıştırılmamıştır.

## Dataset

- Veri seti: [CORD-v2 (naver-clova-ix/cord-v2)](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
- Dataset revision: `7f0115a4b758a71d6473b8d085751692da2fef98`
- Örnekleme / sıralama seed: 42.

| Ayrım | Orijinal veri | Projede kullanılan | Amaç |
|---|---:|---:|---|
| Train / Development | 800 | 80 | Veri analizi, prompt geliştirme ve uygulama deneyleri |
| Validation | 100 | 20 | Yöntem seçimi; prompt deneyinde 10 belge |
| Test | 100 | 100 | Bağımsız final değerlendirme |

Model girdisi `document_id` ve `document_text` alanlarından oluşur; `ground_truth` değerlendirme için ayrı tutulur. Metinler veri setindeki referans transkripsiyonlardan hazırlanmıştır. **Bu proje OCR veya görüntüden fiş okuma performansını ölçmez.**

Final testte 100 benzersiz belge kimliği ve 0 boş metin kaydedilmiştir. Development-test ve validation-test görüntü hash kesişimleri 0 olarak raporlanmıştır; farklı günlerde kullanılan hash algoritmalarının eşdeğerliği bağımsız olarak doğrulanmadığından bu kontrol koşullu yorumlanmalıdır.

## Technologies

| Teknoloji | Kullanım |
|---|---|
| Python | Uygulama, notebook ve CLI |
| Qwen2.5-7B / Ollama | Yerel LLM inference |
| LangChain / LCEL | Prompt ve model orkestrasyonu |
| Pydantic v2 | Structured Output ve şema doğrulaması |
| pandas / Decimal | Deney analizi ve hassas sayısal karşılaştırma |
| Hugging Face Datasets | CORD-v2 veri hazırlığı |
| LangSmith | Temsili örneklerle bağımsız tracing deneyi |
| Jupyter / argparse / unittest.mock | Geliştirme, terminal arayüzü ve kontrollü hata testleri |

## Installation

Ollama'nın kurulu ve yerel servisinin çalışır durumda olması gerekir. Aşağıdaki komutlar mevcut repository yapısında yerel CLI kurulumuna yöneliktir.

```bash
git clone https://github.com/alpaypasali/Ai_Engineer_Part.git
cd Ai_Engineer_Part/Hafta-8/ReceiptParse

python -m venv .venv
source .venv/bin/activate
python -m pip install langchain-core langchain-ollama pydantic pandas

ollama pull qwen2.5:7b
```

Ollama servisi çalışmıyorsa ayrı terminalde `ollama serve` komutunu kullan. Model dosyasının boyutu ve çalışma performansı donanıma bağlıdır. Notebook deneyleri için ek olarak `langchain`, `langchain-text-splitters`, `langsmith`, `datasets`, `python-dotenv`, `jupyter` ve `matplotlib` gibi deney bağımlılıkları gerekebilir.

Sürüm kilitli bir bağımlılık manifesti doğrulanmamıştır; bu nedenle kurulum komutları temel kurulum rehberidir, birebir ortam reproduksiyonu garantisi değildir. CLI için LangSmith API anahtarı gerekli değildir; tracing kapalıdır.

## Usage

**Doğrudan metin:**

```bash
python predict.py --text "CHICKEN BURGER 2 x 25000 SUBTOTAL 50000 TOTAL 50000"
```

**Metin dosyası:**

`receipt.txt` (UTF-8):

```text
CHICKEN BURGER
2 x 25000
50000

SUBTOTAL 50000
TOTAL 50000
```

```bash
python predict.py --file receipt.txt
```

`--text` ve `--file` birbirini dışlayan seçeneklerdir. Gerçek demo çıktısının kısaltılmış hali:

```json
{
  "status": "VALIDATED",
  "requires_review": false,
  "json_valid": true,
  "schema_valid": true,
  "financial_status": "NOT_VERIFIABLE",
  "data": {
    "items": [{"name": "CHICKEN BURGER", "quantity": "2", "unit_price": "25000", "line_total": "50000"}],
    "subtotal": "50000",
    "total": "50000"
  },
  "review_reasons": []
}
```

Eksik finansal bilgi incelemeye yönlendirilebilir. Boş girdi `INVALID_INPUT`; bulunamayan dosya `FILE_NOT_FOUND`; okunamayan dosya `FILE_READ_ERROR` ile yönetilir. Son hata türü kodda desteklenir ancak ayrıca denenmemiştir. Terminal çıktısının JSON olması ile model cevabının `json_valid` durumu farklıdır.

## Prompt Experiments

Aynı 10 validation belgesi üzerinde üç prompt yöntemi karşılaştırıldı (30 inference, yöntem başına 79 referans alanı).

| Metrik | Zero-Shot | Schema-Guided | Few-Shot |
|---|---:|---:|---:|
| JSON Validity | %0 | %100 | %100 |
| Schema Validity | %0 | %90 | %100 |
| Total Exact Match | %0 | %90 | %100 |
| Item Name Exact Match | %0 | %95,65 | %95,65 |
| Line Total Exact Match | %0 | %82,61 | %91,30 |
| **Field Micro-F1** | **%0** | **%92,41** | **%96,20** |
| Ortalama latency (sn) | 3,1374 | 3,7672 | 4,3096 |
| Ortalama input token | 136,3 | 1623,3 | 2276,3 |

Zero-Shot çıktılarındaki Markdown code block nedeniyle başlangıçtaki katı JSON ayrıştırma başarısız olmuştur. Sonraki gün Markdown fence temizliği uygulandığında bu çıktılar ayrıştırılabilmiş, ancak şema geçerliliği %0 kalmıştır. Dolayısıyla %0 skoru modelin ham metninde hiçbir doğru bilgi bulunmadığını göstermez.

Few-Shot yöntemi bu küçük validation örnekleminde en yüksek F1 değerini verdiği için seçilmiştir. Bunun karşılığında prompt uzunluğu ve token tüketimi artmıştır. Salı ve cuma Few-Shot örneklerinin farklılığı nedeniyle bu deney ile final sonuçları kontrollü tek-değişken karşılaştırması değildir.

### Separate Experiments

Final pipeline dışında yürütülen deneyler:

| Deney | Kaydedilmiş sonuç |
|---|---|
| Output Parsers | Str, JSON ve Pydantic parser'ları incelendi; 30 kayıtta JSON geçerliliği %66,67'den %100'e çıktı, şema geçerliliği 19/30 kaldı. |
| Memory / Message History | Oturum bazlı geçmiş, session isolation ve geçmişi temizleme davranışı uygulandı. |
| Streaming | Tek fişte ilk görünür çıktı: invoke 3,347 sn, stream 0,035 sn; toplam süre 3,347 / 3,103 sn. Genel hız garantisi değil. |
| Chunking | Üç development fişinde Full Text 3 çağrı / 7415 input token; Chunk-Based 11 çağrı / 24961 input token. Süre 40,57 / 65,01 sn. |
| Source Grounding | 10 validation belgesinde 96 kontrol: 63 desteklenen, 1 desteklenmeyen, 32 doğrulanamayan alan. Destek oranı 63/64 = %98,44. |
| LangSmith | Temsili fişle 1 başarılı trace; 2,68 sn chain latency, yaklaşık 2011 token, 3 child run. |

Chunking karşılaştırmasında satır tutarı eşleşmesi %37,04'ten %48,15'e yükselse de fazla ürünler, birleştirme çakışmaları ve daha yüksek maliyet oluşmuştur. Chunk-Based toplam eşleşmesinin %100 olması bir manuel düzeltme içerir (öncesinde 2/3). Kısa fişlerde Full Text tercih edilmiştir. Source Grounding oranı extraction doğruluğu değildir; yanlış alan ilişkilerini ve eksik alanları her zaman tespit edemez. Bu deneyler final pipeline'a entegre edilmemiştir.

## Final Evaluation

100 bağımsız test belgesinin tamamı işlenmiş, başarısız kayıtlar değerlendirme dışında bırakılmamıştır. Dört hedef alan değerlendirilmiştir: `items.name`, `items.quantity`, `items.line_total` ve `total`.

| Metrik | Sonuç |
|---|---:|
| JSON Validity | %99 (99/100) |
| Schema Validity | %89 (89/100) |
| Total Exact Match | %71,25 (57/80) |
| Item Name Exact Match | %79,28 (199/251) |
| Quantity Exact Match | %83,57 (173/207) |
| Line Total Exact Match | %58,02 (123/212) |
| Field Precision | %75,82 |
| Field Recall | %73,60 |
| **Field Micro-F1** | **%74,70** |
| Human Review Rate | %66 (66/100) |
| Mean / P95 Latency | 6,02 / 12,84 sn |
| Toplam pipeline süresi | 602,28 sn |
| Ortalama input / output token | Ölçülmedi |

> **Payda notu:** Total Exact Match %71,25, 100 belgenin yalnızca 80 değerlendirilebilir genel toplam referansına dayanır: 57 doğru, 23 yanlış/eksik, 15 normalize edilemeyen ve 5 eksik referans. Bu oran 100 belgenin %71,25'inin doğru olduğu anlamına gelmez.

916 karşılaştırma satırında 750 değerlendirilebilir referans, 104 eksik referans durumu (fazla tahmin pozisyonları dahil) ve 62 normalizasyon dışı referans bulunmuştur. Mevcut referansların değerlendirme kapsamı %92,36'dır. Ana ürünler sıra bazlı eşleştirilmiştir; alt ürünler ve opsiyonel alanlar F1 kapsamı dışındadır. Yanlış değer FP ve FN olarak, eksik tahmin FN olarak, referansı bulunmayan üretilmiş değer FP olarak sayılmıştır. Belirsiz referanslar hariç tutulmuştur. Kullanılabilir prediction dönmeyen belgelerde geçerli referanslar FN sayılmıştır; ham çıktı saklanmadığından şema geçersiz belgelerin okunabilir alanları ayrıca değerlendirilememiştir.

`TP=552`, `FP=176`, `FN=198`; `Micro-F1 = 2TP / (2TP + FP + FN)`. Bu, kaydedilmiş pipeline alan performansıdır; yalnızca modelin ham extraction yeteneği değildir.

### Validation vs Final Test

| Metrik | Validation (10) | Final Test (100) |
|---|---:|---:|
| JSON Validity | %100 | %99 |
| Schema Validity | %100 | %89 |
| Total Exact Match | %100 | %71,25 |
| Item Name Exact Match | %95,65 | %79,28 |
| Line Total Exact Match | %91,30 | %58,02 |
| Field Micro-F1 | %96,20 | %74,70 |
| Mean Latency | 4,31 sn | 6,02 sn |

Örneklem büyüklüğü, Few-Shot örneklerinin değişmesi, normalizasyon ve başarısız çıktı değerlendirme kapsamı farklıdır. F1 düşüşünün tamamı genelleme kaybına bağlanamaz. Latency ölçüm kapsamı da farklı olduğundan doğrudan hız kıyaslaması yapılmamıştır. Final sonuçlara göre model, prompt veya karar kuralları optimize edilmemiştir.

### Human Review & Release Checks

| Kontrol | Sonuç |
|---|---:|
| VALIDATED / REQUIRES_REVIEW | 34 / 66 |
| Financial PASS / FAIL / NOT_VERIFIABLE | 0 / 16 / 84 |
| Gerekli proje dosyaları | 15/15 mevcut |
| Reproducibility | 11 PASS, 2 RECORDED, 0 FAIL |
| Bağımsız CLI çağrıları | 4/4 ayrıştırılabilir JSON, 4/4 schema valid |
| Final metrik tutarlılığı | 11/11 PASS |
| Final otomatik hata testleri | 3/3 PASS |
| Son CLI dosya iyileştirmesi | 2/2 manuel demo başarılı |

Üç otomatik hata testi: Invalid Input, Invalid JSON ve Financial Mismatch. Testlerde model çağrısı yapılmamıştır. Önceki günlerin çalıştırılmamış test paketleri bu sayıya dahil değildir. Dört bağımsız CLI çağrısı bir temsili ve üç development fişinden oluşur; biri otomatik kabul, üçü insan incelemesi sonucu üretmiştir. Bu demo oranı genel model performansı değildir.

## CLI Demo

Aşağıdaki görseller uygulamanın gerçek terminal çıktılarıdır.

### 1. Valid Receipt

Ürün, miktar, satır tutarı, subtotal ve total çıkarıldı; karar `VALIDATED`. Eksik opsiyonel finansal bilgiler nedeniyle `financial_status=NOT_VERIFIABLE` kaldı.

![Geçerli fiş CLI çıktısı](figures/cli_valid_receipt.png)

### 2. Missing Financial Information

Eksik tutarlar `null` olarak döndü; `MISSING_TOTAL` ve `INSUFFICIENT_INFORMATION` nedenleriyle inceleme istendi.

![Eksik finansal bilgili fiş CLI çıktısı](figures/cli_missing_information.png)

### 3. Empty Input Handling

Boş girdi model çağrısı gerektirmeden `INVALID_INPUT` ile reddedildi.

![Boş girdi CLI çıktısı](figures/cli_empty_input.png)

## Reliability & Limitations

- **Yapısal geçerlilik ≠ doğruluk:** %99 JSON geçerliliğine karşılık satır tutarı doğruluğu %58,02'dir.
- **Finansal tutarlılık ≠ kaynak doğruluğu:** Birim fiyat ve satır tutarı karışabilir; tutarlı sayılar yanlış ürünlerle ilişkilendirilebilir. `test_29` hatalı ürün hiyerarşisi ve miktar içerdiği halde otomatik kabul edilmiştir.
- **Sayı formatları:** Binlik ayırıcı / ondalık ayırıcı ayrımı hatalara yol açabilir. Referans normalizasyonu final değerlendirme sırasında düzeltilmiş, 62 alan kapsam dışında kalmıştır.
- **Şema sınırı:** Alt ürün hiyerarşisi, rounding ve nakit dışı ödeme gibi bazı bilgiler mevcut şemada ayrı olarak temsil edilememektedir (`test_99`). Sıra bazlı eşleştirme eksik/fazla ürünlerden etkilenir.
- **Gözlemlenebilirlik:** Final ham model cevapları ve token değerleri saklanmadığından başarısız kayıtların ayrıntılı kök neden analizi sınırlıdır. LangSmith temsili denemedir; final inference sırasında kapalıdır.
- **Konfigürasyon:** COFFEE/PIZZA örnekleri release kodunda doğrulanmıştır; salı validation örnekleriyle farklıdır. Tam prompt kayıtları, model ağırlık özeti ve sabitlenmiş ortam bağımlılıkları doğrulanmamıştır.
- **Kapsam:** OCR, gerçek finansal iş akışı, kapsamlı güvenlik/performans testleri ve production deployment yapılmamıştır. Source Grounding aktif değildir. Okunamayan dosya ve boş dosya dalları ayrı CLI demolarıyla doğrulanmamıştır.

| Kullanım alanı | Release kararı |
|---|---|
| Eğitim / GitHub portföyü / yerel GenAI prototipi | APPROVED |
| İnsan denetimli bilgi çıkarımı | PROTOTYPE ONLY |
| Tam otomatik muhasebe / production deployment | REJECTED |

## Project Structure

Aşağıdaki yapı temel proje ve dokümantasyon dosyalarını gösterir. Deney verileri ve belge içerikli tahminler yalnızca lisans/gizlilik kontrolü uygunsa paylaşılmalıdır.

```text
ReceiptParse/
├── README.md
├── predict.py
├── receipt.txt
├── configs/
│   └── receipt_schema_v1_1.json
├── src/
│   ├── schemas.py
│   └── extraction.py
├── notebooks/
│   ├── 01_document_data_analysis.ipynb
│   ├── 02_prompt_engineering_extraction.ipynb
│   ├── 03_chains_output_validation.ipynb
│   ├── 04_memory_streaming_chunking.ipynb
│   ├── 05_final_evaluation.ipynb
│   └── 06_project_release.ipynb
├── figures/
│   ├── cli_valid_receipt.png
│   ├── cli_missing_information.png
│   └── cli_empty_input.png
└── reports/
    ├── prompt_comparison.csv
    ├── parser_comparison.csv
    ├── pipeline_results.csv
    ├── streaming_comparison.csv
    ├── chunking_comparison.csv
    ├── source_grounding_summary.csv
    ├── final_test_predictions.jsonl
    ├── final_test_metrics.csv
    ├── final_error_analysis.csv
    ├── artifact_integrity.csv
    ├── reproducibility_check.csv
    ├── final_test_results.csv
    ├── model_card.md
    └── week_08_final_review.md
```

**Dokümantasyon:** [Model Card](reports/model_card.md) · [Haftalık final rapor](reports/week_08_final_review.md) · [Final metrikler](reports/final_test_metrics.csv) · [Hata analizi](reports/final_error_analysis.csv)

API anahtarları, `.env`, model ağırlıkları ve paylaşım izni doğrulanmamış ham belge içerikleri repository'ye eklenmemelidir. Bu README yerel eğitim prototipini belgeler; production garantisi vermez.
