# FactCheck AI - AI-Powered Fake News Detection System

FactCheck AI is a full-stack fake news detection web application that uses NLP preprocessing, TF-IDF vectorization, and machine learning to classify a news article as likely fake or real.

## Project Overview 

The app allows a user to paste a headline or article, preprocesses the text, transforms it using TF-IDF, and predicts the class using a trained model. The result includes the predicted label, class probabilities, and the confidence score produced by the trained model.

## Features

- News validation and input checks
- Dataset validation before training
- Text preprocessing with NLTK
- Article language detection, sentiment percentages, readability, and text statistics
- Trained-vectorizer keyword extraction and NLTK named-entity recognition
- Coefficient-based positive and negative model feature explanations
- PDF reports containing prediction and article analysis
- TF-IDF vectorization
- Logistic Regression, Multinomial Naive Bayes, and Linear SVM models
- Model comparison and evaluation
- Prediction history with MongoDB
- Dashboard with charts
- Responsive professional UI
- Render deployment ready

## Architecture

```text
USER
  |
  v
HTML/CSS/JavaScript
  |
  v
Flask API
  |
  v
Input Validation
  |
  v
Text Preprocessing
  |
  v
TF-IDF
  |
  v
Machine Learning
  |
  +---------+---------+
  |         |         |
  v         v         v
Logistic  Naive    SVM
Regression Bayes
  |         |         |
  +---------+---------+
            |
            v
        Best Model
            |
            v
        FAKE / REAL
            |
            v
     Confidence / Probability
            |
       +----+-----+
       |          |
       v          v
    Frontend    MongoDB
    Result      History
                  |
                  v
               Dashboard
```

## Tech Stack

- Python
- Flask
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Joblib
- Matplotlib
- Seaborn
- langdetect
- ReportLab
- MongoDB with PyMongo
- HTML, CSS, JavaScript

## Dataset Setup

Place the dataset at:

```text
ml/dataset/train.csv
```

The expected columns are:

- id
- title
- text
- label

The labels must be:

- 0 = Fake
- 1 = Real

## Folder Structure

```text
Fake-News-Detection/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── Procfile
├── ml/
│   ├── __init__.py
│   ├── train_model.py
│   ├── preprocess.py
│   ├── predict.py
│   ├── evaluate_model.py
│   ├── check_dataset.py
│   ├── dataset/
│   │   └── train.csv
│   ├── models/
│   │   ├── best_model.pkl
│   │   ├── tfidf_vectorizer.pkl
│   │   ├── model_metadata.pkl
│   │   └── metrics.json
│   └── reports/
│       ├── confusion_matrix.png
│       └── model_comparison.png
├── database/
│   ├── __init__.py
│   └── mongodb.py
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── check_news.html
│   ├── result.html
│   ├── history.html
│   ├── dashboard.html
│   ├── about.html
│   └── 404.html
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   ├── script.js
│   │   ├── check_news.js
│   │   ├── history.js
│   │   └── dashboard.js
│   └── images/
└── tests/
    ├── test_preprocessing.py
    ├── test_prediction.py
    └── test_routes.py
```

## Installation

1. Create a virtual environment:

```bash
python -m venv venv
```

2. Activate it:

Windows:

```bash
venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## NLTK Setup

Install the NLTK models and lexicons used for text processing, sentiment, and named-entity recognition once after installing `requirements.txt`:

```bash
python -m nltk.downloader stopwords wordnet punkt_tab vader_lexicon averaged_perceptron_tagger_eng maxent_ne_chunker_tab words
```

The app reports sentiment or entity extraction as unavailable when a required NLTK resource is missing; it does not substitute guessed results.

## Dataset Validation

Run:

```bash
python ml/check_dataset.py
```

This prints the dataset shape, columns, sample rows, missing values, duplicates, and label distribution, and validates the required fields.

## Training Model

Run:

```bash
python ml/train_model.py
```

This will:

- validate the dataset
- fill missing values
- remove duplicates
- combine title and text
- preprocess text
- split into train/test sets
- vectorize text using TF-IDF
- train Logistic Regression, Naive Bayes, and SVM
- compare the models
- save the best model and vectorizer
- store metrics and reports

## Running Flask
## Added Analysis Modules

The prediction response includes measured NLP statistics, VADER sentence sentiment, TF-IDF keywords, NLTK entities, and coefficient-based explainability. The saved model and vectorizer are loaded once and reused for predictions. Prediction history stores these analysis fields in MongoDB when available and falls back to the local JSON store.

The module directory is available at `/modules`; model comparison is at `/models`; dataset quality is at `/dataset`. `POST /api/analyze-text`, `POST /api/summarize`, and `POST /api/report.pdf` provide the related tools.

## Running Flask

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## MongoDB Setup

1. Install MongoDB locally or use MongoDB Atlas.
2. Set the environment variable in a .env file:

```env
FLASK_SECRET_KEY=your_secret_key
MONGODB_URI=mongodb://localhost:27017/
```

The app uses the database name `fake_news_db` and the collection `predictions`.
If MongoDB is not configured or unavailable, predictions are stored locally in `instance/predictions.json` so history and dashboard statistics remain available.

## Environment Variables

Create a `.env` file from `.env.example`:

```env
FLASK_SECRET_KEY=your_secret_key
MONGODB_URI=mongodb://localhost:27017/
```

## API Documentation

### POST /api/predict

Request:

```json
{
  "news": "A news article to classify."
}
```

Response:

```json
{
  "success": true,
  "prediction": "REAL",
  "label": 1,
  "confidence": 85.0,
  "nlp_analysis": {
    "word_count": "calculated from the submitted article",
    "character_count": "calculated from the submitted article",
    "sentence_count": "calculated from the submitted article",
    "sentiment_percentages": "positive, neutral, and negative sentence shares"
  },
  "keywords": ["terms ranked by TF-IDF"],
  "entities": {
    "people": [],
    "organizations": [],
    "locations": [],
    "dates": []
  },
  "explainability": {
    "important_features": "weighted by the selected model coefficients and article TF-IDF values",
    "positive_features": [],
    "negative_features": []
  }
}
```

Other analysis endpoints are `POST /api/analyze-text`, `POST /api/summarize`, and `POST /api/report.pdf`. URL extraction at `POST /api/extract-url` also returns available source title, publisher, author, publication time, and canonical URL metadata. The module directory is `/modules`, model comparison is `/models`, and dataset inspection is `/dataset`.

## Model Evaluation

The evaluation report includes:

- accuracy
- precision
- recall
- F1 score
- confusion matrix
- classification report
- model comparison chart

## Testing

Run:

```bash
pytest
```

## Deployment

This project is prepared for Render deployment.

1. Push the project to GitHub.
2. Create a new Render web service.
3. Set the Python environment.
4. Use the provided `Procfile`.
5. Add environment variables in Render.

Example:

```text
FLASK_SECRET_KEY=your_secret_key
MONGODB_URI=your_mongodb_connection_string
```

## Limitations

- The model depends on the training dataset.
- Dataset bias can affect predictions.
- Text classification cannot independently establish factual truth.
- New misinformation can differ from training examples.
- Model confidence is not factual certainty.
- External fact-checking may still be required.

## Future Enhancements

- BERT and transformer-based models
- Real-time news verification
- Source credibility analysis
- Improved probability calibration

## Disclaimer

This classification is generated by a machine-learning model and should not be treated as definitive proof that an article is true or false. Important information should be verified using reliable sources.

## Copyright

© 2026 FactCheck AI
