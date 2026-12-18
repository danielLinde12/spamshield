# SpamShield: Spam & Phishing Message Detector

SpamShield is a web app that tells you whether a text message or email is **spam/phishing** or **safe**. Paste in a message and the app shows a verdict, how confident the model is, and the words that most influenced the decision.

Final project for CSC/DSP 310 (Data Science) at the University of Rhode Island, Fall 2026.

## Try it

- **Live app:** https://spamshielddsp310.streamlit.app/ (runs in the browser, nothing to install; if it says the app is asleep, click the button to wake it and wait about 30 seconds)
- **Full report notebook:** [Open in Google Colab](https://colab.research.google.com/github/danielLinde12/spamshield/blob/main/spamshield_report_app/SpamShield_ReportFinal.ipynb), then **Runtime → Run all**. It downloads the data itself; the app launch cells at the end are optional.
- **Run the app on your own computer** (Python 3.10–3.12):
  ```bash
  git clone https://github.com/danielLinde12/spamshield.git
  cd spamshield/spamshield_report_app
  python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  streamlit run app.py
  ```

The app, its trained model and the report notebook are all in [`spamshield_report_app/`](spamshield_report_app/).

## Team

| Member | Role | Owns |
| --- | --- | --- |
| Kevin Chen | Data lead | Datasets, cleaning, text preprocessing, exploratory analysis |
| Daniel Linde | Modeling lead | TF-IDF features, model training and tuning, evaluation |
| Mark Grover | App lead | Streamlit GUI, connecting the saved model, app testing |

## How it works

1. **Clean** the text: lowercase, remove punctuation, and replace links, phone numbers and email addresses with tokens (`URL`, `PHONE`, `EMAIL`).
2. **Vectorize** each message with TF-IDF.
3. **Train and compare** three classifiers: Multinomial Naive Bayes (baseline), Logistic Regression, and Linear SVM.
4. **Evaluate** on a held-out 20% test set using precision, recall, F1 and confusion matrices. The data is imbalanced (about 13% spam), so we pick the model with the best F1, not the best accuracy.
5. **Serve** the best model in a Streamlit app, which highlights the words that pushed a message toward spam.

## Data

- **SMS Spam Collection** – UCI Machine Learning Repository: 5,574 English text messages labeled `ham` (4,827) or `spam` (747).
  https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Phishing email dataset** – _[add name and link once chosen]_

Raw data files go in `data/raw/` and are not committed to the repo (see `.gitignore`). Download them using the links above.

## Project structure

```
spamshield/
├── data/
│   ├── raw/            # original downloaded datasets (not committed)
│   └── processed/      # cleaned data (not committed)
├── notebooks/          # EDA and model comparison notebooks
├── src/                # reusable code: cleaning, features, training
├── models/             # saved model + vectorizer (.joblib, not committed)
├── app/
│   └── app.py          # Streamlit app
├── requirements.txt
└── README.md
```

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/<your-username>/spamshield.git
cd spamshield
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the app

```bash
streamlit run app/app.py
```

The app opens in your browser at http://localhost:8501.

## Results

_[Fill in once the models are trained]_

| Model | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Naive Bayes (baseline) | | | |
| Logistic Regression | | | |
| Linear SVM | | | |

## Tools

scikit-learn, pandas, NumPy, NLTK, matplotlib, seaborn, joblib, Streamlit, Jupyter.
