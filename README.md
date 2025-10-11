# 🎬 Netflix Movies and TV Shows ML Project

## 📌 Project Overview
This project focuses on analyzing and building predictive Machine Learning models using the **Netflix Movies and TV Shows dataset**.  
The main goal is to classify whether a given title on Netflix is a **Movie** or a **TV Show** based on various features such as duration, release year, and genre.

Through this project, we aim to explore data-driven insights and demonstrate how machine learning can enhance **content categorization** and **recommendation systems** for streaming platforms.

---

## 🧩 Objectives
- Clean, preprocess, and explore the Netflix dataset.
- Perform feature engineering and handle missing values, outliers, and categorical encoding.
- Implement multiple machine learning models for classification.
- Compare model performance and select the best one for deployment.
- Apply model explainability tools (SHAP) to understand key influencing features.

---

## 📊 Dataset
**Dataset Name:** Netflix Movies and TV Shows Clustering Dataset  
**Source:** Kaggle (or mention your source if custom)  
**File Used:** `NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv`  

### Key Features:
- `show_id` – Unique identifier for each title  
- `type` – Movie or TV Show  
- `title` – Name of the title  
- `director` – Director’s name  
- `cast` – Leading actors involved  
- `country` – Country of origin  
- `date_added` – Date added to Netflix  
- `release_year` – Year of release  
- `rating` – Content rating  
- `duration` – Duration of Movie/Show  
- `listed_in` – Genre classification  
- `description` – Brief summary  

---

## 🧹 Data Preprocessing
Key preprocessing steps included:
1. **Handling Missing Values** – Replaced missing values with "Unknown" or filled numerically where applicable.  
2. **Outlier Treatment** – Used IQR method to cap extreme values in numerical columns.  
3. **Categorical Encoding** – Applied Label Encoding and One-Hot Encoding based on variable type.  
4. **Text Cleaning** – Expanded contractions, removed punctuations, URLs, stopwords, and normalized text.  
5. **Feature Engineering** – Created new features like:
   - `content_age` = 2025 - release_year  
   - `num_genres` = number of genres per title  
6. **Feature Scaling** – Used **StandardScaler** for uniform feature distribution.  
7. **Handling Imbalance** – Applied **SMOTE** to balance Movie vs. TV Show classes.  

---

## 🧠 Machine Learning Models Implemented
Three ML models were implemented and compared:

### 🔹 **Model 1: Logistic Regression**
- Served as a simple and interpretable baseline model.
- Achieved high accuracy but limited by linear assumptions.

### 🔹 **Model 2: Random Forest Classifier**
- Captured non-linear patterns effectively.
- Used **RandomizedSearchCV** for hyperparameter tuning.
- Achieved near-perfect performance and improved generalization.

### 🔹 **Model 3: XGBoost (Final Model)**
- Best-performing model after tuning.
- Achieved **~100% accuracy** on test data.
- Used **SHAP** for model explainability and feature importance.
- Identified key influencing features: `release_year`, `duration_num`, and `num_genres`.

---

## ⚙️ Model Evaluation
**Metrics Used:**
- Accuracy  
- Precision  
- Recall  
- F1-Score  
- ROC-AUC  

These metrics were selected for their relevance in measuring model reliability, particularly precision and recall, which are crucial for business impact in classification tasks.

---

## 🧩 Model Explainability
Used **SHAP (SHapley Additive exPlanations)** to interpret feature importance and understand model decisions.  
Top contributing features:
1. `release_year`
2. `duration_num`
3. `num_genres`

This helps build business trust in the model and ensures transparent recommendations.

---

## 💾 Model Saving and Deployment
- The final **XGBoost model** was saved using:
  ```python
  joblib.dump(xgb_best, 'netflix_xgb_best_model.joblib')
