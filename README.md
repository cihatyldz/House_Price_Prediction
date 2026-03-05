# 🏠 House Price Prediction with Machine Learning

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-006600?logo=xgboost&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0-150458?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

Farklı tipteki evlerin fiyatlarını tahmin etmek için 5 farklı makine öğrenmesi modelinin eğitildiği, kapsamlı keşifsel veri analizi (EDA), feature engineering ve hiperparametre optimizasyonu içeren uçtan uca bir regresyon projesidir.

**🏆 En İyi Model:** XGBoost (Tuned) — **R² = 0.9053 | RMSE = 26,955 | MAE = 16,364**

---

## 📋 İçindekiler

- [Proje Hakkında](#-proje-hakkında)
- [Veri Seti](#-veri-seti)
- [Metodoloji](#-metodoloji)
- [Model Performansları](#-model-performansları)
- [Feature Engineering](#-feature-engineering)
- [Hiperparametre Optimizasyonu](#-hiperparametre-optimizasyonu)
- [Feature Importance](#-feature-importance)
- [Kurulum ve Kullanım](#-kurulum-ve-kullanım)
- [Proje Yapısı](#-proje-yapısı)

---

## 🎯 Proje Hakkında

Bu projede **Ames Housing** veri seti kullanılarak ev fiyat tahmini yapılmıştır. Proje, veri ön işleme aşamasından model değerlendirmesine kadar tam bir makine öğrenmesi pipeline'ı içermektedir. Data leakage'a karşı önlemler alınmış, modeller hem K-Fold Cross-Validation hem de ayrı tutulan test seti üzerinde değerlendirilmiştir.

### Temel Özellikler

- **5 farklı regresyon modeli** ile karşılaştırmalı analiz
- **5-Fold Cross-Validation** ile güvenilir performans ölçümü
- **15+ yeni değişken** oluşturularak feature engineering
- **Outlier suppression** ve eksik veri analizi
- **Hiperparametre optimizasyonu** (RandomizedSearchCV)
- **Residual analizi** ile model varsayımlarının doğrulanması
- **Data leakage önlemi:** StandardScaler yalnızca eğitim verisi üzerinde fit edilmiştir

---

## 📊 Veri Seti

| Özellik | Değer |
|---|---|
| **Kaynak** | [Ames Housing Dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) |
| **Gözlem Sayısı** | 1,460 |
| **Değişken Sayısı** | 81 (43 kategorik, 38 sayısal) |
| **Hedef Değişken** | `SalePrice` |
| **Fiyat Aralığı** | $34,900 – $755,000 |
| **Ortalama Fiyat** | $180,921 |
| **Medyan Fiyat** | $163,000 |

Veri seti; evin fiziksel özellikleri (alan, kat sayısı, garaj), kalite puanları (genel kalite, dış cephe, mutfak), konum bilgileri (mahalle, arsa konfigürasyonu) ve satış detayları (satış tipi, koşul, yıl) gibi kapsamlı bilgiler içermektedir.

### Eksik Veri Dağılımı

Toplam **7,829** eksik değer tespit edilmiştir. `PoolQC` (%99.5), `MiscFeature` (%96.3), `Alley` (%93.8) gibi değişkenlerdeki boş değerler evin ilgili özelliğe sahip olmadığını ifade etmekte olup "No" ile doldurulmuştur. Kalan sayısal eksik değerler **median**, kategorik eksik değerler ise **mode** ile impute edilmiştir.

---

## 🔬 Metodoloji

```
1. Data Loading & Inspection
2. Missing Data Analysis
3. Exploratory Data Analysis (EDA)
   ├── Sayısal değişken dağılımları
   ├── Kategorik değişken dağılımları
   ├── Hedef değişken analizi (skewness, kurtosis, outlier)
   ├── Korelasyon matrisi
   └── Kategorik değişkenler vs hedef değişken
4. Feature Engineering
   ├── Outlier suppression (IQR tabanlı)
   ├── Eksik veri imputation
   ├── Rare encoding
   └── 15+ yeni değişken oluşturma
5. Data Preprocessing (Label Encoding + One-Hot Encoding)
6. Train-Test Split (%80-%20) & Scaling (data leakage yok)
7. Model Training (5 model, 5-Fold CV)
8. Test Set Evaluation
9. Hyperparameter Optimization (RandomizedSearchCV)
10. Feature Importance Analysis
11. Residual Analysis
12. Final Model Comparison
```

---

## 📈 Model Performansları

### Cross-Validation Sonuçları (5-Fold)

| Model | CV Mean R² | CV Std R² | CV Mean RMSE | CV Mean MAE |
|---|:---:|:---:|:---:|:---:|
| **Gradient Boosting** | 0.8703 | ±0.0367 | 27,596 | 16,088 |
| **Random Forest** | 0.8511 | ±0.0435 | 29,545 | 17,445 |
| **XGBoost** | 0.8464 | ±0.0334 | 30,082 | 18,313 |
| **Linear Regression** | 0.7941 | ±0.0786 | 34,522 | 20,135 |
| **Decision Tree** | 0.7264 | ±0.0429 | 40,340 | 26,327 |

### Test Set Sonuçları (Hold-out %20)

| Model | Test R² | Test RMSE | Test MAE |
|---|:---:|:---:|:---:|
| 🏆 **XGBoost (Tuned)** | **0.9053** | **26,955** | **16,364** |
| Gradient Boosting | 0.8997 | 27,733 | 16,574 |
| XGBoost (Default) | 0.8945 | 28,444 | 17,586 |
| Random Forest | 0.8874 | 29,390 | 17,380 |
| Linear Regression | 0.8539 | 33,482 | 20,608 |
| Decision Tree | 0.8490 | 34,030 | 22,861 |

---

## 🛠️ Feature Engineering

Projede domain bilgisine dayalı **15+ yeni değişken** oluşturulmuştur:

| Yeni Değişken | Açıklama | SalePrice Etkisi |
|---|---|---|
| `TotalQual` | 14 kalite değişkeninin toplamı | Yüksek |
| `NEW_TotalHouseArea` | Toplam kat alanı + bodrum | Çok Yüksek |
| `NEW_TotalSqFeet` | GrLivArea + TotalBsmtSF | Çok Yüksek |
| `NEW_1st*GrLiv` | 1. kat × yaşam alanı etkileşimi | Yüksek |
| `NEW_Garage*GrLiv` | Garaj × yaşam alanı etkileşimi | Orta |
| `NEW_TotalFlrSF` | 1. kat + 2. kat toplam alan | Yüksek |
| `NEW_TotalBsmtFin` | Toplam bitmiş bodrum alanı | Orta |
| `NEW_PorchArea` | Tüm veranda alanları toplamı | Düşük |
| `NEW_HouseAge` | Satış yılı − yapım yılı | Orta |
| `NEW_Restoration` | Tadilat yılı − yapım yılı | Orta |
| `NEW_OverallGrade` | OverallQual × OverallCond | Yüksek |
| `NEW_LotRatio` | Yaşam alanı / arsa alanı | Orta |
| `NEW_RatioArea` | Toplam ev alanı / arsa alanı | Orta |
| `NEW_GarageAge` | Garaj yapım − ev yapım yılı | Düşük |
| `NEW_DifArea` | Arsa − bina − garaj − veranda | Orta |

---

## ⚙️ Hiperparametre Optimizasyonu

En iyi 2 model üzerinde **RandomizedSearchCV** ile hiperparametre araması yapılmıştır.

### XGBoost (Tuned) — Final Champion

| Parametre | Değer |
|---|---|
| `n_estimators` | 300 |
| `max_depth` | 7 |
| `learning_rate` | 0.05 |
| `subsample` | 0.9 |
| `colsample_bytree` | 0.8 |
| `min_child_weight` | 3 |

**Tuning öncesi → sonrası:** R² = 0.8945 → **0.9053** (Δ = +0.0108)

### Random Forest (Tuned)

| Parametre | Değer |
|---|---|
| `n_estimators` | 300 |
| `max_depth` | None |
| `min_samples_split` | 5 |
| `min_samples_leaf` | 2 |

---

## 🔍 Feature Importance

XGBoost (Tuned) modeline göre en etkili 5 değişken:

| Sıra | Değişken | Önem Skoru |
|:---:|---|:---:|
| 1 | `OverallQual` | 0.4033 |
| 2 | `NEW_TotalHouseArea` | 0.1275 |
| 3 | `NEW_TotalSqFeet` | 0.0736 |
| 4 | `BsmtQual` | 0.0473 |
| 5 | `NEW_1st*GrLiv` | 0.0434 |

> **Genel kalite puanı** (`OverallQual`) tek başına toplam önemin ~%40'ını oluşturmaktadır. Feature engineering ile oluşturulan alan bazlı değişkenler (`NEW_TotalHouseArea`, `NEW_TotalSqFeet`) de modele güçlü katkı sağlamıştır.

---

## 🚀 Kurulum ve Kullanım

### Gereksinimler

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
```

### Çalıştırma

```bash
# Repository'yi klonlayın
git clone https://github.com/YOUR_USERNAME/house-price-prediction.git
cd house-price-prediction

# Jupyter Notebook'u başlatın
jupyter notebook house_price.ipynb
```

Alternatif olarak projeyi doğrudan **Google Colab** üzerinde çalıştırabilirsiniz:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/house-price-prediction/blob/main/house_price.ipynb)

---

## 📁 Proje Yapısı

```
house-price-prediction/
│
├── house_price.ipynb    # Ana notebook (EDA, modelleme, değerlendirme)
├── train.csv            # Eğitim veri seti (1,460 gözlem, 81 değişken)
└── README.md            # Proje dokümantasyonu
```

---

## 🧰 Kullanılan Teknolojiler

| Kategori | Kütüphaneler |
|---|---|
| **Veri İşleme** | NumPy, Pandas |
| **Görselleştirme** | Matplotlib, Seaborn |
| **Modelleme** | scikit-learn, XGBoost |
| **Ön İşleme** | StandardScaler, LabelEncoder, One-Hot Encoding |
| **Değerlendirme** | R², RMSE, MAE, K-Fold CV, GridSearchCV |

---

## 📝 Sonuçlar

- 5 model arasından **XGBoost (Tuned)** en yüksek performansı göstermiştir (**R² = 0.9053**)
- Feature engineering ile oluşturulan alan ve kalite değişkenleri modele önemli katkı sağlamıştır
- Residual analizi, modelin düşük bias'a sahip olduğunu göstermektedir (ortalama residual ≈ 0)
- Data leakage önlemleri sayesinde CV ve test set sonuçları tutarlıdır
- `OverallQual` değişkeni tek başına en güçlü tahmin edici olup ev fiyatının ~%40'ını açıklamaktadır

---

<div align="center">

⭐ Bu proje faydalı olduysa yıldız bırakmayı unutmayın!

</div>
