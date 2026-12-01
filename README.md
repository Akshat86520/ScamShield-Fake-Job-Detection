# 🛡️ ScamShield – NLP-Based Fake Job Detection System

ScamShield is a Machine Learning-based fake job detection system that analyzes job descriptions using Natural Language Processing (NLP) techniques. It identifies suspicious patterns and helps users assess the potential risk associated with online job postings.

The system uses **TF-IDF (Term Frequency–Inverse Document Frequency)** for text feature extraction and **Logistic Regression** for classification. It categorizes job postings into three risk levels: Low Risk, Medium Risk, and High Risk.

---

## 📌 Problem Statement

Online job scams are increasing, and fraudulent recruiters often use misleading job descriptions to attract job seekers. These postings may involve fake employment opportunities, registration fees, upfront payments, and requests for sensitive personal information.

Job seekers may struggle to distinguish legitimate opportunities from suspicious ones.

ScamShield aims to address this problem by analyzing job descriptions and identifying suspicious textual patterns using Machine Learning and NLP.

## 🎯 Objectives

- Detect potentially fraudulent job postings using Machine Learning.
- Analyze job descriptions through NLP techniques.
- Identify suspicious keywords and phrases.
- Classify job postings into Low, Medium, and High risk categories.
- Provide a simple interface for users to analyze job descriptions.
- Maintain user accounts and analysis history.

## ✨ Key Features

- **User Authentication:** Registration and login functionality.
- **Job Description Analysis:** Users can submit job descriptions for analysis.
- **Machine Learning Prediction:** Uses a trained Logistic Regression model.
- **TF-IDF Feature Extraction:** Converts textual job descriptions into numerical features.
- **Risk Classification:** Displays Low, Medium, or High risk categories.
- **Suspicious Phrase Detection:** Identifies potentially suspicious terms and payment-related expressions.
- **Analysis Dashboard:** Provides an interface for accessing the system.
- **Analysis History:** Allows users to review previous analyses.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Flask | Backend web framework |
| HTML5 | Webpage structure |
| CSS3 | Frontend styling |
| SQLite | Database management |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Job classification |
| Joblib | Saving and loading trained ML models |
| Pandas | Dataset handling |

## 🤖 Machine Learning Workflow

ScamShield follows these main steps:

1. **Dataset Collection:** Uses a fake job postings dataset for model development.
2. **Data Preprocessing:** Cleans the dataset and prepares textual information for training.
3. **Text Vectorization:** Applies TF-IDF to convert text into numerical features.
4. **Model Training:** Trains a Logistic Regression classifier using the processed data.
5. **Model Saving:** Stores the trained model and TF-IDF vectorizer using Joblib.
6. **Prediction:** Processes user-submitted job descriptions and generates predictions.
7. **Risk Assessment:** Presents the analysis in Low, Medium, or High risk categories.

### Machine Learning Algorithms

**TF-IDF (Term Frequency–Inverse Document Frequency)**

TF-IDF converts text into numerical vectors by measuring the importance of words within documents relative to the dataset.

**Logistic Regression**

Logistic Regression is a supervised Machine Learning classification algorithm used to predict the class of a job posting based on its extracted text features.

## 📂 Project Structure

```text
ScamShield/
│
├── dataset/
│   ├── fake_job_postings.csv
│   └── Project Documents
│
├── model/
│   ├── fake_job_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── risk_thresholds.pkl
│
├── static/
│   ├── css/
│   ├── images/
│   └── videos/
│
├── templates/
│   ├── analyze.html
│   ├── dashboard.html
│   ├── history.html
│   ├── login.html
│   ├── result.html
│   └── signup.html
│
├── app.py
├── check_dataset.py
├── train_model.py
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

Follow these steps to run ScamShield locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Akshat86520/ScamShield-Fake-Job-Detection.git
```

### 2. Navigate to the Project Directory

```bash
cd ScamShield-Fake-Job-Detection
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

Make sure `requirements.txt` is created with the project's actual Python dependencies before running this command.

### 6. Run the Application

```bash
python app.py
```

Open the local URL displayed in your terminal in a web browser.

**Note:** The SQLite database is not included in the repository. It must be initialized locally using the application's database initialization logic. The trained model and vectorizer files are included in the repository.

## 🔮 Future Scope

- Improve model performance using additional training data.
- Experiment with advanced NLP techniques and transformer-based models.
- Integrate real-time job posting analysis through external job APIs.
- Improve detection of suspicious recruiter behaviour.
- Add explainable AI to provide better reasons behind risk predictions.
- Develop browser extension support for analyzing job postings directly from job portals.

## ⚠️ Disclaimer

ScamShield is an academic Machine Learning project intended to assist users in identifying potentially suspicious job postings. Its predictions are not a guarantee that a job is genuine or fraudulent. Users should independently verify recruiters and organizations before sharing personal information or making payments.

## 👨‍💻 Project Information

**Project Name:** ScamShield – NLP-Based Fake Job Detection Using Machine Learning

**Project Type:** Academic Major Project

**Technology Domain:** Machine Learning, Natural Language Processing, Web Development

**Repository:** [ScamShield on GitHub](https://github.com/Akshat86520/ScamShield-Fake-Job-Detection)

---

⭐ If you find this project interesting, consider giving the repository a star!