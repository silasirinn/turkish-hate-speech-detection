# 🇹🇷 Türkçe Nefret Söylemi Tespiti  
### Morfolojik Analiz vs Baseline Karşılaştırması

Bu proje, Türkçe metinlerde nefret söylemi tespitinde **morfolojik ön işlemenin etkisini** incelemek amacıyla geliştirilmiştir.

## 🎯 Amaç
- Baseline (temel temizlik) yaklaşımı
- Morph Lite (kural tabanlı ek kırpma)
- Morph Real (Zemberek tabanlı morfolojik analiz)
yaklaşımlarını karşılaştırmak

---

## 🧠 Kullanılan Modeller
- **TF-IDF + Logistic Regression**
- **BERTurk (dbmdz/bert-base-turkish-cased)**

---

## 🔄 Akışlar (Flows)

| Akış | Açıklama |
|---|---|
| Baseline | Temel metin temizleme |
| Morph Lite | Hafif kural tabanlı kök bulma |
| Morph Real | Zemberek ile gerçek morfolojik analiz |

---

## 📊 Değerlendirme Metrikleri
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

## 🧪 Deney Ortamı
- Python 3.10+
- FastAPI
- Scikit-learn
- Transformers (BERTurk)
- Zemberek (opsiyonel)

---

## 🖥️ Arayüz Özellikleri
- CSV yükleme
- Deney parametrelerini ayarlama
- Akış karşılaştırması
- Canlı test (inference)

---

## ⚠️ Not
Bu çalışma **araştırma amaçlıdır** ve otomatik karar sistemi değildir.

---

## 🚀 Çalıştırma

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload