# HealthBrief

**Parametre verimli biyomedikal araştırma özetleme ve bilimsel güvenilirlik değerlendirmesi**

![Python](https://img.shields.io/badge/Python-3.14.4-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-Seq2Seq-EE4C2C?logo=pytorch&logoColor=white) ![PEFT](https://img.shields.io/badge/PEFT-LoRA-5B57A6) ![Testler](https://img.shields.io/badge/pytest-12%2F12%20PASS-238636) ![Durum](https://img.shields.io/badge/Status-Research%20Prototype-D97706)

> **Araştırma prototipi — Gerçek kullanıma hazır değil (Research Prototype — Not Production-Ready)**  
> HealthBrief deneysel bir araştırma sistemidir; tıbbi tavsiye veya otonom bilimsel yorumlama aracı değildir. Her özet insan incelemesi gerektirir. Model ağırlıklarının ve kaynak içeren dosyaların herkese açık paylaşımı, kullanım haklarının doğrulanmasına bağlıdır.

| Bağımsız değerlendirme | ROUGE-L iyileşmesi | Bilimsel güvenilirlik |
| :--- | :--- | :--- |
| 100 makale · 200 tahmin | 3.746519 → **14.359853** | 10 makalelik ayrı incelemede LoRA desteklenen iddia oranı **%35,42** |

[Genel bakış](#1-projeye-genel-bakış) · [Yöntem](#5-yöntem) · [Sonuçlar](#6-sonuçlar) · [Yeniden üretilebilirlik](#9-yeniden-üretilebilirlik) · [Model Kartı](reports/model_card.md)

## 1. Projeye genel bakış

HealthBrief, uzun ve teknik biyomedikal araştırma makalelerini uzman olmayan okuyucular için anlaşılır İngilizce özetlere dönüştürmenin hafif bir sequence-to-sequence model ile mümkün olup olmadığını araştırır. **FLAN-T5-small**, Low-Rank Adaptation (LoRA) ile uyarlanmış; decoding davranışı incelenmiş ve dondurulmuş temel model ile fine-tuning uygulanmış model bağımsız holdout üzerinde karşılaştırılmıştır.

Temel bulgu bir kalite ödünleşmesidir: fine-tuning, referans özetlerle sözcüksel örtüşmeyi önemli ölçüde artırmış ancak bilimsel çelişkileri, terminoloji hatalarını ve temel bilgi kayıplarını ortadan kaldırmamıştır. Bu nedenle eğitim başarısı, değerlendirme ve yayımlama kararı birbirinden ayrı ele alınır.

## 2. Neden bu proje?

Biyomedikal literatür uzun, uzmanlık gerektiren ve genel okuyucu için yorumlanması zor metinlerden oluşur. Sade özetler araştırmalara erişimi kolaylaştırabilir; ancak nedensellik yönünü tersine çeviren veya tedavi sonucunu yanlış aktaran ikna edici bir özet, eksik bir özetten daha yanıltıcı olabilir.

HealthBrief üç boyutu ayrı değerlendirir: referansla örtüşme (ROUGE), üretim davranışı (uzunluk, EOS, tekrar) ve bilimsel kaynak sadakati (iddia düzeyinde doğrulama ve temel bulgu kapsamı). Mühendislik hedefi tek bir metriği optimize etmek veya klinik fayda iddia etmek değil, kazanımları ve başarısızlık örüntülerini belgelemektir.

## 3. Teknik altyapı

| Teknoloji | Kullanım |
|---|---|
| Python | Ana geliştirme dili ve inference paketi |
| PyTorch | Eğitim, tensör işlemleri ve karma hassasiyet |
| Hugging Face Transformers | T5 encoder–decoder, tokenization ve generation |
| PEFT | LoRA eğitimi, adapter kaydetme ve yükleme |
| Hugging Face Datasets | Örnekleme, veri hazırlama ve yerel dosyalar |
| Evaluate / ROUGE | Referans temelli otomatik değerlendirme |
| Pandas / NumPy | Analiz, raporlama ve eşleştirilmiş bootstrap |
| Matplotlib | Keşifsel grafikler |
| Pytest | Otomatik bütünlük ve regresyon testleri |

## 4. Veri seti

[BioLaySumm/BioLaySumm2025-eLife](https://huggingface.co/datasets/BioLaySumm/BioLaySumm2025-eLife), biyomedikal araştırma makaleleri ve bunlara ait sade İngilizce referans özetleri içerir.

| Veri ayrımı | Orijinal veri seti | Proje alt kümesi | Amaç |
|---|---:|---:|---|
| Train | 4.346 | 500 | LoRA optimizasyonu |
| Validation | 241 | 100 | Geliştirme, model ve config seçimi |
| Dev-20 | Validation alt kümesi | 20 | Üretim metrikleri ve decoding deneyleri |
| Final holdout | Orijinal validation'ın kalan bölümü | 100 | Bağımsız referans temelli değerlendirme |
| Orijinal resmî test | 142 | 100 | Örneklendi; final ROUGE için referans yok |

Dev-20 ek bir veri ayrımı değildir. Holdout, normalize edilmiş 100 benzersiz makale hash'i ve 100 boş olmayan referans içerir. Train ve validation ile birebir makale kimliği kesişimi sıfırdır. Yakın kopyalar ve temel modelin ön eğitiminde makalelere maruz kalmış olması dışlanmamıştır.

İlk streaming örneklemesi seed 42 ve 1.000 buffer boyutu ile yapılmıştır. Veri seti revision'ı ilk örneklemeden sonra kaydedildiğinden tarihsel indirme kaynağı tam doğrulanmış değildir. Lisans ve veri sınırlılıkları için [Model Kartı](reports/model_card.md) incelenebilir.

## 5. Yöntem

```mermaid
flowchart TD
    A[Biyomedikal araştırma makaleleri] --> B[Veri kalitesi analizi]
    B --> C[Source Selection V1]
    C --> D[Tokenization]
    D --> E[FLAN-T5-small]
    E --> F[LoRA eğitimi]
    F --> G[Validation ve ROUGE]
    G --> H[Decoding deneyleri]
    H --> I[Bağımsız holdout]
    I --> J[Bilimsel doğruluk incelemesi]
    J --> K[Yayımlama kararı]
```

### Kaynak hazırlama ve eğitim

Source Selection V1, tanınabilen Abstract ve Conclusion/Discussion/Results bölümlerine öncelik verir. Başlıklar tanınamadığında giriş metni ve araştırma sonucu belirteçleri içeren bir paragraf kullanılır. Talimat, kaynak ve özel tokenlar toplam 512 encoder tokenlık bütçeyi paylaşır. Bu yaklaşım hesaplama maliyetini sınırlar ancak önemli bilimsel kanıtların kaybına neden olabilir.

| Eğitim ayarı | Değer |
|---|---|
| Temel model | `google/flan-t5-small` |
| Eğitilebilir LoRA parametresi | 344.064 / 77.305.216 (%0,4451) |
| Rank / alpha / dropout | 8 / 16 / 0.05 |
| Hedef modüller | `q`, `v` (48 projeksiyon) |
| Epoch / optimizer adımı | 3 / 96 |
| Learning rate | `2e-4` |
| Micro-batch / accumulation | 4 / 4 (nominal effective batch 16) |
| Encoder / eğitim hedefi sınırı | 512 / 768 |
| Hassasiyet | BF16 mixed precision; quantization yok |
| Seçilen checkpoint | `checkpoint-96` (geliştirme verisiyle) |

### Kontrollü decoding deneyleri

| Config | Max length | Beams | Repetition penalty | No-repeat n-gram |
|---|---:|---:|---:|---:|
| A — Orijinal | 768 | 1 | 1.0 | 0 |
| B — Kısa | 256 | 1 | 1.0 | 0 |
| C — Tekrar engelleme | 256 | 1 | 1.0 | 3 |

Üç ayar da greedy decoding (`do_sample=False`) ile çalıştırıldı. 20 sabit makale, iki model durumu ve üç config toplam 120 üretim oluşturdu. Config C holdout açılmadan önce seçildi. Holdout sonuçlarına göre yeniden eğitim veya model seçimi yapılmadı.

## 6. Sonuçlar

### Bağımsız holdout — model başına 100 makale

Her iki model Source Selection V1, kayıtlı tokenizer, Config C, CUDA BF16 autocast ve batch size 4 ile çalıştırıldı. ROUGE F1, stemming ile 0–100 ölçeğinde raporlandı; tüm tahminler ve tam referans özetleri değerlendirmeye alındı.

| Metrik | Zero-Shot | LoRA |
|---|---:|---:|
| ROUGE-1 | 4,66 | **26,07** |
| ROUGE-2 | 1,08 | **5,50** |
| ROUGE-L | 3,75 | **14,36** |

| Üretim metriği | Zero-Shot | LoRA |
|---|---:|---:|
| Ortalama içerik tokenı | 26,11 | 213,93 |
| Erken EOS | %100 | %60 |
| Uzunluk sınırına ulaşma | %0 | %40 |
| Repeated trigram ratio (0–1) | 0.000400 | 0.000559 |
| Boş çıktı | 0/100 | 0/100 |

Toplulaştırılmış ROUGE-L skorları 3.746519 ve 14.359853, fark +10.613334 puandır. Makale bazlı eşleştirilmiş aritmetik ortalama fark **10.605737** puandır. Seed 42 ile 1.000 eşleştirilmiş percentile bootstrap tekrarında %95 güven aralığı **[9.940739, 11.230661]** elde edildi. LoRA 98/100 makalede daha yüksek ROUGE-L sağladı. Bu aralık örneklemdeki sözcüksel örtüşme artışına ilişkindir; bilimsel doğruluğu ölçmez.

### Bilimsel doğruluk — 10 makale, 20 özet

Holdout içinden skor kullanılmadan deterministik olarak seçilen 10 makale üzerinde yapay zekâ destekli nitel inceleme yapıldı. Toplu otomatik metrikler seçimden önce görülmüştü; inceleme tamamen kör değildi. İddialar hem modelin gördüğü 512 tokenlık girdi hem de tam makale açısından ayrı değerlendirildi. Bağımsız biyomedikal uzman doğrulaması yapılmadı.

| Metrik | Zero-Shot C | LoRA C |
|---|---:|---:|
| Değerlendirilebilir iddia | 13 | 48 |
| Desteklenen iddia oranı (girdi ve tam makale) | **%61,54** | %35,42 |
| Tam makaleyle çelişen iddia | 5 | 18 |
| Tam makale çelişki oranı | %38,46 | %37,50 |
| Tam makalede doğrulanamayan iddia | 0 | 13 |
| Anlamlandırılamayan kayıt | 1 | 12 |
| Çelişki içeren özet | 3/10 | 8/10 |
| Terminoloji hatası içeren özet | 2/10 | 10/10 |
| Eksiksiz aktarılan temel bulgu (katı ölçüt) | 0/30 | 0/30 |
| Kısmen aktarılan temel bulgu | 2/30 | 7/30 |
| Ciddi tekrar içeren özet | 0/10 | 0/10 |

Desteklenme oranının paydasına anlamlandırılamayan kayıtlar dahil edilmez; bunlar ayrıca raporlanır. `Not Verifiable`, `Contradicted` ile aynı değildir. LoRA daha çok iddia ürettiğinden hem sayı hem oran önemlidir: değerlendirilebilir iddialar içinde çelişki oranı biraz daha düşükken mutlak çelişki sayısı ve çelişki içeren özet sayısı daha yüksektir. Katı ölçüte göre iki model de 30 temel bulgudan hiçbirini eksiksiz aktaramamıştır. Küçük örneklem sonuçları tüm biyomedikal literatüre genellenemez.

## 7. Temel bulgular

**Bulgu 1 — LoRA sözcüksel örtüşmeyi artırdı.** Bağımsız holdout ve eşleştirilmiş bootstrap, temel modele göre ROUGE-L artışını destekler. Bu, bilimsel doğruluk veya okunabilirlik kanıtı değildir.

**Bulgu 2 — Decoding kısıtları tekrar davranışını iyileştirdi, bilimsel güvenilirliği garanti etmedi.** Dev-20 üzerinde LoRA A → C geçişinde ortalama repeated trigram ratio 0.956754'ten 0'a, ortalama uzunluk 752,40'tan 201,25 tokena düştü; erken EOS %10'dan %75'e yükseldi. Holdout'ta uzunluk sınırında kesilen ve bilimsel hata içeren özetler devam etti. Trigram kısıtı bir factuality kontrolü değildir.

**Bulgu 3 — Production deployment reddedildi.** Bağımsız incelemede bilimsel çelişkiler, hatalı terminoloji ve yetersiz bilgi kapsamı gözlendi. Araştırma prototipinin belgelenmesi onaylandı, güvenilir bilimsel özetlerin otomatik sunumu onaylanmadı.

## 8. Sınırlılıklar

- **Bağlam:** Prompt ve özel tokenlar dahil 512 encoder tokenı; sonuçlar, niteleyiciler ve deneysel kanıtlar dışarıda kalabilir. Başlık tespiti sezgiseldir.
- **Veri ve kapasite:** 500 makalelik tek küçük model eğitim koşusu; daha fazla veri, kapasite ve farklı seed etkileri denenmedi.
- **Bilimsel hatalar:** Desteksiz tedavi iddiaları, nedensellik yönü hataları, sayısal hatalar, varlık karışıklığı ve aşırı genelleme gözlendi.
- **Kapsam ve sonlanma:** 30 temel bulgunun hiçbiri eksiksiz aktarılmadı; LoRA holdout çıktılarının %40'ı uzunluk sınırına ulaştı.
- **Değerlendirme:** İddia bazlı inceleme yalnızca 10 makaleyi kapsadı; bağımsız uzman doğrulaması, okunabilirlik, kapsamlı geçersiz çıktı oranı ve model bazlı ortalama inference süresi ölçülmedi.
- **Yeniden üretilebilirlik:** İlk model/veri revision geçmişi tam doğrulanamadı. FP32 ve BF16 üretimlerinde kontrollü Dev-20 deneyinin 3/20 örneği farklıydı; donanım, kütüphane sürümleri ve batch boyutu da etkili olabilir.
- **Gerçek kullanım riski:** Araştırma sonuçları çarpıtılabilir. İnsan incelemesi zorunludur; klinik veya otonom bilimsel kararlar kapsam dışıdır.

Gelecek deneyler [future_experiment_plan.md](reports/future_experiment_plan.md) içinde tanımlıdır. Yeni development verisi ve bağımsız değerlendirme protokolü gerektirir; tamamlanmış iyileştirmeler değildir.

## 9. Yeniden üretilebilirlik

### Dondurulmuş dosyalar ve ortam

| Bileşen | Kayıtlı değer |
|---|---|
| Base revision (final yükleme) | `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` |
| Dataset revision (kayıtlı) | `144e9c785e3a309da804eb6786feb38e6596f390` |
| Adapter / checkpoint | `models/healthbrief_best_adapter/` · `checkpoint-96` |
| Tokenizer | Adapter ile birlikte kayıtlı |
| Konfigürasyon | `configs/final_inference_config.json` |
| Config SHA-256 | `b2a97efb8e480cdf168288167c9673cbbffd5cfdb4e9e4f03f69d9fb65eaaa39` |
| Source selection / seed | V1 / 42 |
| Python / PyTorch | 3.14.4 / 2.14.1+cu130 (kayıtlı) |
| Transformers / PEFT / Datasets | 5.14.1 / 0.22.0 / 5.1.0 (kayıtlı) |
| GPU / CUDA | RTX 4060 Laptop GPU / 13.0 |

Config C: `max_length=256` (decoder başlangıcı dahil), `num_beams=1`, `no_repeat_ngram_size=3`, `repetition_penalty=1.0`, `do_sample=False`, `max_new_tokens=None`, `forced_eos_token_id=None`, **kayıtlı `use_cache=None` (JSON `null`)**. Null değer çalışma anındaki gerçek cache davranışının ölçümü değildir. Önceki belgede `True` kaydı tutarsızdı. Eğitim BF16 mixed precision, final holdout CUDA BF16 autocast, CPU inference FP32 kullanır.

İlk eğitimde base revision açıkça sabitlenmedi. Veri revision'ının kayıtlı olması ilk örneklemenin aynı sürümden yapıldığını kanıtlamaz. Aynı seed ve checkpoint her ortamda bit düzeyinde aynı üretimi garanti etmez. Saklanan tahminlerin referans temelli metrikleri yeni generation olmadan denetlenebilir.

### Proje yapısı

```text
HealthBrief/
├── configs/final_inference_config.json
├── data/                          # Yerel, hakları kontrol edilen veri
├── figures/
├── models/healthbrief_best_adapter/ # Yerel adapter ve tokenizer
├── notebooks/
│   ├── 01_data_analysis.ipynb
│   ├── 02_summarization_baseline.ipynb
│   ├── 03_peft_lora_preparation.ipynb
│   ├── 04_lora_training.ipynb
│   ├── 05_peft_inference_factuality.ipynb
│   └── 06_final_evaluation.ipynb
├── reports/
│   ├── model_card.md
│   ├── day_05_final_evaluation.md
│   ├── final_holdout_metrics.csv
│   ├── holdout_bootstrap.csv
│   ├── final_factuality_summary.csv
│   ├── reproducibility_audit.csv
│   ├── inference_smoke_test.csv
│   └── final_test_results.csv
├── src/predict.py
└── tests/test_final_evaluation.py
```

Bu yapı yerel deney düzenini gösterir; bütün dosyaların herkese açık erişilebilir olduğunu garanti etmez. Adapter konfigürasyonu, safetensors ağırlıkları ve tokenizer birlikte tutulmalıdır. Paket veya tam regresyon testleri öncesinde yerel veriler ve gerekli dosyalar yetkili kanallardan edinilmelidir. Uyumlu PyTorch/CUDA ve kayıtlı yazılım ortamı kullanılmalıdır; tam bağımlılık kilit dosyası doğrulanmamıştır.

### Yerel inference

HealthBrief dizininde yapılandırılmış ortam ile validation smoke testini çalıştır:

```bash
python src/predict.py --device cuda
```

CPU FP32 için `--device cpu` kullan. CLI sabit validation smoke testi çalıştırır, etkileşimli makale girişi değildir. Kendi araştırma metnin için Python sınıfını kullan:

```python
from pathlib import Path
from src.predict import HealthBriefSummarizer

summarizer = HealthBriefSummarizer(device="cpu")
article = Path("article.txt").read_text(encoding="utf-8")
result = summarizer.predict(article)
print(result["summary"])
print(result["requires_review"])
```

Önce kullanım hakkına sahip olduğun araştırma metnini yerel `article.txt` dosyasına ekle. BF16 destekleyen CUDA donanımı kullanılabilir. Sınıfı bir kez oluştur ve istekler arasında yeniden kullan. Dönen tanısal alanlar girdi/çıktı token sayısı, EOS, tekrar, uzunluk sınırı ve zorunlu `requires_review=True` bilgisini içerir; bunlar bilimsel doğruluk tahmini değildir.

### Test ve denetim kanıtları — 29 Kasım 2026

```bash
python -m pytest tests/test_final_evaluation.py -v
python -m pytest tests/ -v
```

| Gözlenen kontrol | Sonuç |
|---|---|
| CPU FP32 validation smoke test | 41/41 PASS |
| CUDA BF16 validation smoke test | 41/41 PASS |
| Final pytest paketi | 12/12 PASS (28,75 sn) |
| Dondurulmuş config SHA-256 | Eşleşti |
| Final sayısal CSV denetimi | 7/7 PASS |
| Kayıtlı metadata/dosya kontrolleri | 12/12 PASS |

İlk pytest çalıştırmasında tahmin CSV'sinde `generated_ids` bulunmadığı için iki test başarısız oldu. Notebook belleğindeki özgün token dizileri eklendi; holdout yeniden üretilmedi, metrikler değiştirilmedi. Ardından tüm testler geçti. ROUGE yeniden üretilebilirliği aynı tahmin ve referanslarla doğrulandı. Testler bilimsel geçerliliği kanıtlamaz. Son gözlenen audit tablosunda 14 belge-metrik kontrolü yoktu ve tarihsel kaynak geçmişi doğrulanmamıştı. Day 05 belgesi eski cache/test bilgileri içerebilir. GitHub commit ve push bu belge hazırlanırken doğrulanmadı.

## 10. Araştırma durumu

**Research Prototype — Not Production-Ready (Araştırma prototipi — gerçek kullanıma hazır değil)**

| Karar | Durum |
|---|---|
| Eğitim tamamlandı | Evet |
| Bağımsız değerlendirme tamamlandı | Evet |
| Inference ve regresyon testleri | Kayıtlı ortamda başarılı |
| Bilimsel güvenilirlik | Kanıtlanmadı |
| Araştırma prototipi belgelemesi | APPROVED |
| Production deployment | REJECTED |

Kullanım sınırları, kanıtlar ve lisans için [Model Kartı](reports/model_card.md); haftalık teknik çıkarımlar için [Final İnceleme](reports/week_07_final_review.md) dosyalarına bakılabilir. Sabit revision'daki FLAN-T5-small temel modeli Apache 2.0 lisanslı olarak belgelenmiştir; veri seti yeniden dağıtımı ve adapter paylaşımı hakları kesinleşmemiştir. Ham makaleleri, referans özetleri, kaynak içeren tahminleri ve kanıt alıntılarını gerekli hak incelemesi olmadan herkese açık repoya ekleme. Ayrı proje lisansı doğrulanmamıştır.

### Kaynaklar

[FLAN-T5-small](https://huggingface.co/google/flan-t5-small) · [BioLaySumm2025-eLife](https://huggingface.co/datasets/BioLaySumm/BioLaySumm2025-eLife) · [PEFT checkpoint formatı](https://huggingface.co/docs/peft/developer_guides/checkpoint) · [Hugging Face Model Cards](https://huggingface.co/docs/hub/model-cards)
