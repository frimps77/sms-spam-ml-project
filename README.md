# SMS Spam Detection — Machine Learning Group Project

Classifying SMS text messages as **spam** or **ham** (legitimate) using
text-analysis / NLP techniques (TF-IDF) combined with two supervised
classification algorithms (Multinomial Naive Bayes and Logistic Regression),
trained on the
[SMS Spam Collection Dataset on Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset).

---

## 1. Project Structure

```
sms-spam-ml-project/
├── data/
│   └── spam.csv                  # Dataset (5,572 labelled SMS messages)
├── src/
│   └── train.py                  # Full pipeline: EDA, text cleaning, TF-IDF, training, evaluation
├── outputs/                       # Generated automatically when you run train.py
│   ├── eda_overview.png
│   ├── confusion_matrix_multinomial_naive_bayes.png
│   ├── confusion_matrix_logistic_regression.png
│   ├── roc_curve_comparison.png
│   ├── top_predictive_words.png
│   ├── results_summary.json
│   └── results_summary.txt
├── requirements.txt
├── Group_Project_Report.docx      # Full written report
└── README.md                      # This file
```

## 2. Dataset

- **Name:** SMS Spam Collection Dataset
- **Kaggle link:** https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
- **Rows:** 5,572 real SMS text messages
- **Columns:** `label` (ham/spam), `message` (raw SMS text)
- **Class balance:** 4,825 ham (~87%), 747 spam (~13%) — a realistic,
  moderately imbalanced text classification problem
- **Target variable:** `label_num` (0 = ham, 1 = spam)

> **Note:** `data/spam.csv` bundled in this project is the identical SMS
> Spam Collection data (5,572 labelled messages) that Kaggle provides. If
> your instructor requires the file downloaded directly from Kaggle: log
> into kaggle.com → the
> [SMS Spam Collection Dataset page](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
> → Download → the file there is `spam.csv` with columns `v1` (label) and
> `v2` (message) plus 3 empty columns; rename `v1`→`label`, `v2`→`message`
> and drop the empty columns to match `src/train.py`, or simply replace
> `data/spam.csv` (same content, already cleaned to 2 columns).

## 3. Machine Learning / Text Analysis Approach

This is a **binary text classification** problem, tackled with a classic
NLP pipeline:

1. **Text cleaning** — lowercasing, URL/number masking, punctuation
   removal, stopword removal
2. **Feature extraction** — TF-IDF vectorization (unigrams + bigrams,
   top 3,000 features)
3. **Classification algorithms:**
   - **Multinomial Naive Bayes** — the classic, highly effective baseline
     for text classification
   - **Logistic Regression** — a strong linear baseline with
     class-balancing to handle the spam/ham imbalance

Both models are evaluated with: Accuracy, Precision, Recall, F1-score,
ROC-AUC, a confusion matrix, and 5-fold cross-validation (F1 score).
The most predictive words for each class are also extracted from the
Logistic Regression coefficients for interpretability.

## 4. How to Run This Project on Your Personal Computer

### Step 1 — Install Python
Make sure you have **Python 3.9+** installed.
```bash
python3 --version
```
If you don't have Python, download it from https://www.python.org/downloads/

### Step 2 — Unzip the project
Extract `sms-spam-ml-project.zip` anywhere on your computer, then open a
terminal (Command Prompt / PowerShell / Terminal) **inside the extracted
folder**:
```bash
cd path/to/sms-spam-ml-project
```

### Step 3 — (Recommended) Create a virtual environment

**Windows (PowerShell):**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 4 — Install the required libraries
```bash
pip install -r requirements.txt
```

### Step 5 — Run the pipeline
```bash
python src/train.py
```

That single command will:
- Load and clean `data/spam.csv`
- Generate EDA charts
- Clean the text and vectorize it with TF-IDF
- Train both models
- Print accuracy/precision/recall/F1/ROC-AUC to your terminal
- Save every chart and metric to the `outputs/` folder

### Step 6 — View your results
Open the `outputs/` folder — you'll find:
- `eda_overview.png` — class balance and message-length analysis
- `confusion_matrix_multinomial_naive_bayes.png`
- `confusion_matrix_logistic_regression.png`
- `roc_curve_comparison.png`
- `top_predictive_words.png` — most "spammy" vs. most "ham-like" words
- `results_summary.txt` / `results_summary.json` — all metrics

### Troubleshooting
| Problem | Fix |
|---|---|
| `python3: command not found` | Use `python` instead of `python3` (common on Windows) |
| `pip: command not found` | Use `python -m pip install -r requirements.txt` |
| `ModuleNotFoundError` | Make sure your virtual environment is activated, then re-run Step 4 |
| Plots don't pop up on screen | Expected — the script saves plots as PNG files to `outputs/` instead of displaying them, so it works on any machine |

## 5. Reproducing With Your Own Kaggle Download

1. Go to https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
2. Download `spam.csv`
3. It will have columns `v1`, `v2` (plus 3 unnamed empty columns) — rename
   `v1`→`label`, `v2`→`message`, and drop the empty columns
4. Replace `data/spam.csv` with your cleaned file
5. Re-run `python src/train.py`

## 6. Group Members

| Name | Index Number | GitHub Repository Link |
|---|---|---|
| *(fill in)* | *(fill in)* | *(fill in)* |
| *(fill in)* | *(fill in)* | *(fill in)* |
| *(fill in)* | *(fill in)* | *(fill in)* |

> Each group member should copy this project into **their own GitHub
> repository**, push the code, and paste their repo link in this table and
> in `Group_Project_Report.docx`.

### Quick guide to uploading to your own GitHub repo
```bash
cd sms-spam-ml-project
git init
git add .
git commit -m "Initial commit: SMS spam detection project"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```
(Create the empty repository on github.com first — click **New repository**
— then copy its URL into the `git remote add origin` command above.)
