# 🎫 Support Ticket Classification & Prioritization

## 📌 Project Overview

This project automatically predicts the **category** and **priority** of customer support tickets using Machine Learning and Natural Language Processing (NLP).

It was developed as **Task 2 of the Future Interns Machine Learning Internship Program**.

## 🎯 Objectives

- Classify customer support tickets into appropriate categories.
- Predict ticket priority as High, Medium, or Low.
- Reduce manual ticket classification effort.
- Help support teams organize customer requests.

## 📂 Dataset

The project uses a multilingual customer support ticket dataset containing 20,000 records.

Only English-language tickets were selected for this project.

| Description | Details |
|---|---|
| Original records | 20,000 |
| English tickets | 11,923 |
| Training samples | 9,538 |
| Testing samples | 2,385 |
| Ticket categories | 10 |
| Priority levels | 3 |

Dataset source: Tobi-Bueck customer support tickets dataset.

## ⚙️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Linear Support Vector Classification (LinearSVC)
- Joblib
- Streamlit
- Matplotlib
- Seaborn

## 🔄 Machine Learning Workflow

1. Dataset collection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Text feature extraction using TF-IDF
5. Model training
6. Model evaluation
7. Model comparison
8. Model selection
9. Model saving
10. Streamlit application development

## 🧹 Text Preprocessing

- Converting text to lowercase
- Removing URLs
- Removing punctuation and special characters
- Removing extra spaces
- Stopword removal for the priority model

## 🧠 Models Used

### Ticket Category Classification

- Algorithm: LinearSVC
- Feature extraction: TF-IDF
- Accuracy: 50.99%

### Ticket Priority Classification

- Algorithm: LinearSVC with balanced class weights
- Feature extraction: TF-IDF with stopword removal
- Accuracy: 55.97%

## 📊 Model Performance

| Model | Accuracy | Macro F1-Score | Weighted F1-Score |
|---|---:|---:|---:|
| Category Classification | 50.99% | 47.39% | 50.28% |
| Priority Classification | 55.97% | 53.97% | 55.90% |

These results were measured on the model-selection test set. The models provide baseline predictions and may produce incorrect classifications.

## 📁 Project Structure

```text
Support_Ticket_Classification/
│
├── data/
│   ├── customer_support_tickets.csv
│   └── dataset-tickets-multi-lang-4-20k.csv
│
├── models/
│   ├── category_model.pkl
│   ├── priority_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── priority_model_stopwords.pkl
│   └── priority_tfidf_stopwords.pkl
│
├── notebooks/
│   ├── eda.ipynb
│   └── new_eda.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── evaluation.py
│   └── prediction.py
│
├── app.py
├── .gitignore
└── README.md
```

## 💻 Application Features

- User-friendly Streamlit interface
- Ticket subject and description input
- Automatic ticket category prediction
- Automatic priority prediction
- Color-coded priority results
- Model performance display

## ▶️ How to Run the Project

### 1. Install required libraries

```bash
pip install pandas numpy scikit-learn joblib streamlit matplotlib seaborn nltk
```

### 2. Run the Streamlit application

```bash
streamlit run app.py
```

### 3. Enter ticket details

Enter the ticket subject and description, then click **Predict Ticket**.

## 🔮 Future Improvements

- Improve classification accuracy.
- Experiment with advanced NLP models.
- Add independent final model evaluation.
- Support multiple languages.
- Enable bulk ticket classification.
- Add prediction explanations.
- Deploy the application online.

## 👩‍💻 Author

**Sravani Guntreddi**

Machine Learning Internship — Future Interns

## 📜 Internship Task

**Task 2: Support Ticket Classification & Prioritization**

Future Interns Machine Learning Internship Program.