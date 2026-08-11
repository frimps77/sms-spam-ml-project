const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow,
  TableCell, WidthType, ShadingType, AlignmentType, ImageRun, PageBreak,
  Header, Footer, PageNumber
} = require("docx");

const results = JSON.parse(fs.readFileSync("outputs/results_summary.json", "utf8"));

// ---------- helpers ----------
const PAGE_W = 12240, PAGE_H = 15840; // US Letter DXA

function h1(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_1, spacing: { before: 300, after: 150 } });
}
function h2(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_2, spacing: { before: 250, after: 120 } });
}
function p(text, opts = {}) {
  return new Paragraph({
    spacing: { after: 150 },
    children: [new TextRun({ text, ...opts })],
  });
}
function bullet(text) {
  return new Paragraph({ text, bullet: { level: 0 }, spacing: { after: 80 } });
}
function img(path, width, height) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 200 },
    children: [
      new ImageRun({
        type: "png",
        data: fs.readFileSync(path),
        transformation: { width, height },
      }),
    ],
  });
}
function caption(text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 300 },
    children: [new TextRun({ text, italics: true, size: 20 })],
  });
}
function cell(text, opts = {}) {
  return new TableCell({
    width: { size: opts.width || 2500, type: WidthType.DXA },
    shading: opts.header ? { fill: "1F4E79", type: ShadingType.CLEAR } : undefined,
    children: [new Paragraph({
      children: [new TextRun({ text, bold: !!opts.header, color: opts.header ? "FFFFFF" : "000000" })],
    })],
  });
}

// ---------- metrics table ----------
const metricRows = [
  new TableRow({ children: [
    cell("Model", { header: true, width: 2600 }),
    cell("Accuracy", { header: true, width: 1520 }),
    cell("Precision", { header: true, width: 1520 }),
    cell("Recall", { header: true, width: 1520 }),
    cell("F1-score", { header: true, width: 1520 }),
    cell("ROC-AUC", { header: true, width: 1520 }),
  ]}),
];
for (const [name, m] of Object.entries(results)) {
  metricRows.push(new TableRow({ children: [
    cell(name, { width: 2600 }),
    cell(String(m.accuracy), { width: 1520 }),
    cell(String(m.precision), { width: 1520 }),
    cell(String(m.recall), { width: 1520 }),
    cell(String(m.f1_score), { width: 1520 }),
    cell(String(m.roc_auc), { width: 1520 }),
  ]}));
}
const metricsTable = new Table({
  width: { size: 10200, type: WidthType.DXA },
  columnWidths: [2600, 1520, 1520, 1520, 1520, 1520],
  rows: metricRows,
});

const cvRows = [
  new TableRow({ children: [
    cell("Model", { header: true, width: 4000 }),
    cell("5-Fold CV Mean F1", { header: true, width: 3100 }),
    cell("5-Fold CV Std Dev", { header: true, width: 3100 }),
  ]}),
];
for (const [name, m] of Object.entries(results)) {
  cvRows.push(new TableRow({ children: [
    cell(name, { width: 4000 }),
    cell(String(m.cv_f1_mean), { width: 3100 }),
    cell(String(m.cv_f1_std), { width: 3100 }),
  ]}));
}
const cvTable = new Table({
  width: { size: 10200, type: WidthType.DXA },
  columnWidths: [4000, 3100, 3100],
  rows: cvRows,
});

// ---------- members table ----------
function membersTable() {
  const header = new TableRow({ children: [
    cell("Name", { header: true, width: 3400 }),
    cell("Index Number", { header: true, width: 2400 }),
    cell("GitHub Repository Link", { header: true, width: 4400 }),
  ]});
  const blank = () => new TableRow({ children: [
    cell("", { width: 3400 }), cell("", { width: 2400 }), cell("", { width: 4400 }),
  ]});
  return new Table({
    width: { size: 10200, type: WidthType.DXA },
    columnWidths: [3400, 2400, 4400],
    rows: [header, blank(), blank(), blank(), blank()],
  });
}

// ---------- document ----------
const doc = new Document({
  sections: [
    // Title page
    {
      properties: { page: { size: { width: PAGE_W, height: PAGE_H } } },
      children: [
        new Paragraph({ spacing: { before: 2000 }, alignment: AlignmentType.CENTER,
          children: [new TextRun({ text: "Machine Learning Group Project Report", bold: true, size: 44 })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 300, after: 3000 },
          children: [new TextRun({ text: "SMS Spam Detection Using Text Analysis (TF-IDF) with Naive Bayes and Logistic Regression", size: 28, italics: true })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 },
          children: [new TextRun({ text: "Dataset Source: Kaggle — SMS Spam Collection Dataset", size: 24 })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 },
          children: [new TextRun({ text: "https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset", size: 22, color: "1155CC" })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 1500, after: 100 },
          children: [new TextRun({ text: "Group Members:", bold: true, size: 24 })] }),
        membersTable(),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 1500 },
          children: [new TextRun({ text: "Date: August 2026", size: 22 })] }),
        new Paragraph({ children: [new PageBreak()] }),
      ],
    },
    // Main content
    {
      properties: { page: { size: { width: PAGE_W, height: PAGE_H } } },
      headers: { default: new Header({ children: [new Paragraph({
        alignment: AlignmentType.RIGHT,
        children: [new TextRun({ text: "SMS Spam Detection — ML Project Report", size: 18, color: "888888" })],
      })] }) },
      footers: { default: new Footer({ children: [new Paragraph({
        alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: ["Page ", PageNumber.CURRENT, " of ", PageNumber.TOTAL_PAGES], size: 18 })],
      })] }) },
      children: [
        h1("Table of Contents"),
        p("1. Introduction"),
        p("2. Dataset Description"),
        p("3. Exploratory Data Analysis"),
        p("4. Text Preprocessing and Feature Extraction"),
        p("5. Machine Learning Methodology"),
        p("6. Results and Evaluation"),
        p("7. Discussion"),
        p("8. Conclusion"),
        p("9. How to Run the Project"),
        p("10. Group Members and GitHub Repositories"),
        p("11. References"),
        new Paragraph({ children: [new PageBreak()] }),

        h1("1. Introduction"),
        p("Unsolicited spam text messages are a persistent nuisance and, in many cases, a vector for fraud and phishing attacks. Automatically distinguishing spam messages from legitimate (\"ham\") ones is a classic natural language processing (NLP) problem and a widely used benchmark task in machine learning education. This project applies text-analysis-based machine learning to the SMS Spam Collection Dataset obtained from Kaggle, with the goal of automatically classifying an SMS message as spam or ham based on its textual content."),
        p("The objectives of this project are to: (1) explore the structure and characteristics of spam versus legitimate messages; (2) clean and transform raw text into numerical features suitable for machine learning using TF-IDF vectorization; (3) train and compare two text classification algorithms — Multinomial Naive Bayes and Logistic Regression; and (4) evaluate and interpret model performance, including identifying which words are most indicative of spam."),

        h1("2. Dataset Description"),
        p("The dataset was obtained from Kaggle (https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) and contains 5,572 real SMS text messages collected for spam research, each labelled as either \"ham\" (legitimate, 4,825 messages, ~87%) or \"spam\" (747 messages, ~13%). This class imbalance is realistic of real-world spam filtering and was addressed by using class-balanced weighting during Logistic Regression training and by reporting precision, recall, and F1-score in addition to accuracy."),
        p("Dataset attributes:"),
        bullet("label — the target class: 'ham' or 'spam'"),
        bullet("message — the raw text content of the SMS message"),

        h1("3. Exploratory Data Analysis"),
        p("Exploratory analysis was performed to understand class balance and how spam messages differ structurally from legitimate ones. The figure below shows: (top-left) the class balance, confirming the dataset is imbalanced toward ham messages; (top-right) message length distribution by class, showing spam messages tend to be noticeably longer; (bottom-left) word count distribution by class, echoing the same pattern; and (bottom-right) the average character length per class, which shows spam messages average roughly twice the length of ham messages. This makes intuitive sense — spam messages often contain promotional text, phone numbers, and call-to-action phrases that legitimate personal texts do not."),
        img("outputs/eda_overview.png", 580, 435),
        caption("Figure 1. Exploratory data analysis of the SMS Spam Collection dataset."),

        h1("4. Text Preprocessing and Feature Extraction"),
        p("Raw SMS text cannot be fed directly into a machine learning algorithm — it must first be cleaned and converted into numerical features. The following preprocessing pipeline was applied:"),
        bullet("Lowercasing all text to ensure consistent word matching."),
        bullet("Replacing URLs with a placeholder token (urltoken) and numeric digit sequences with a placeholder token (numtoken), since the presence of a link or number is often more informative than its exact value."),
        bullet("Removing punctuation."),
        bullet("Removing common English stopwords (e.g., 'the', 'is', 'and') that carry little discriminative meaning."),
        bullet("Converting the cleaned text into numerical features using TF-IDF (Term Frequency-Inverse Document Frequency) vectorization, which weights words by how distinctive they are to a message rather than simply how often they appear. Both single words (unigrams) and two-word phrases (bigrams) were included, capped at the 3,000 most informative features."),
        bullet("The cleaned dataset was split into training (80%) and testing (20%) sets using stratified sampling to preserve the original spam/ham class ratio in both sets."),

        h1("5. Machine Learning Methodology"),
        h2("5.1 Multinomial Naive Bayes"),
        p("Multinomial Naive Bayes is a probabilistic classifier based on Bayes' theorem, assuming conditional independence between word features given the class label. Despite this simplifying assumption, it is a long-standing and highly effective baseline for text classification tasks such as spam filtering, and is computationally efficient even on high-dimensional TF-IDF feature spaces."),
        h2("5.2 Logistic Regression"),
        p("Logistic Regression is a linear model that estimates the probability of a binary outcome using the logistic (sigmoid) function. It was trained with class-balanced weighting to compensate for the spam/ham class imbalance, and provides interpretable coefficients that indicate how strongly each word is associated with the spam or ham class."),
        h2("5.3 Evaluation Strategy"),
        p("Both models were evaluated on the same held-out 20% test set using accuracy, precision, recall, F1-score, and ROC-AUC. Because the dataset is imbalanced, F1-score and recall are particularly important — a model that always predicts 'ham' would achieve ~87% accuracy while being useless as a spam filter. 5-fold cross-validation (scored by F1) was also performed on the training set to assess the stability of each model."),

        h1("6. Results and Evaluation"),
        p("Table 1 summarises the performance of both models on the test set."),
        metricsTable,
        new Paragraph({ spacing: { before: 200, after: 300 }, children: [new TextRun({ text: "Table 1. Test set performance comparison.", italics: true, size: 20 })] }),
        p("Table 2 shows the 5-fold cross-validation F1-score results computed on the training set."),
        cvTable,
        new Paragraph({ spacing: { before: 200, after: 300 }, children: [new TextRun({ text: "Table 2. 5-fold cross-validation F1-score.", italics: true, size: 20 })] }),

        new Paragraph({ children: [new PageBreak()] }),
        h2("6.1 Confusion Matrices"),
        p("The confusion matrices below show the counts of true/false positives and negatives for each model on the test set."),
        img("outputs/confusion_matrix_multinomial_naive_bayes.png", 350, 280),
        caption("Figure 2. Confusion matrix — Multinomial Naive Bayes."),
        img("outputs/confusion_matrix_logistic_regression.png", 350, 280),
        caption("Figure 3. Confusion matrix — Logistic Regression."),

        h2("6.2 ROC Curve Comparison"),
        p("The ROC curve plots the true positive rate against the false positive rate at various classification thresholds. A larger area under the curve (AUC) indicates a better-performing classifier."),
        img("outputs/roc_curve_comparison.png", 480, 400),
        caption("Figure 4. ROC curve comparison between Multinomial Naive Bayes and Logistic Regression."),

        h2("6.3 Most Predictive Words"),
        p("Examining the Logistic Regression coefficients reveals which words most strongly push a message toward being classified as spam or ham, offering an interpretable view into what the model has learned."),
        img("outputs/top_predictive_words.png", 560, 340),
        caption("Figure 5. Top words most indicative of spam (left) and ham (right)."),

        h1("7. Discussion"),
        p("Both models achieved strong performance, with accuracy above 96% and ROC-AUC above 0.98. Multinomial Naive Bayes achieved perfect precision (no legitimate message was ever misclassified as spam) but slightly lower recall, meaning it missed a small fraction of actual spam messages. Logistic Regression, using class-balanced weighting, achieved higher recall at a modest cost to precision, meaning it caught more spam but occasionally flagged a legitimate message. This precision/recall trade-off is an important practical consideration: an SMS spam filter that blocks a real message (a false positive) may be more disruptive to a user than one that occasionally lets a spam message through (a false negative), so Naive Bayes' near-perfect precision may be preferable in a production filter."),
        p("The top predictive words align well with intuition: spam-indicative words include free, call, text, claim, and numeric/URL placeholder tokens (reflecting the phone numbers and links common in promotional spam), while ham-indicative words are everyday conversational terms. A limitation of this study is that the dataset is drawn from a specific time period and region, so vocabulary patterns may shift over time (e.g., new scam wording) and the model would benefit from periodic retraining. Future work could explore deep learning approaches (e.g., LSTM or transformer-based models), additional feature engineering (e.g., punctuation density, capitalization patterns), and hyperparameter tuning via grid search."),

        h1("8. Conclusion"),
        p("This project successfully applied a text-analysis machine learning pipeline — TF-IDF feature extraction combined with Multinomial Naive Bayes and Logistic Regression — to the Kaggle SMS Spam Collection dataset. Both models achieved strong results (96-98% accuracy, ROC-AUC above 0.98), with message length, presence of numbers/URLs, and specific promotional vocabulary emerging as the most important signals distinguishing spam from legitimate messages. The project demonstrates a complete, reproducible NLP machine learning workflow: data acquisition, exploratory analysis, text preprocessing, feature extraction, model training, and rigorous evaluation."),

        h1("9. How to Run the Project"),
        p("Full setup instructions are provided in the README.md file included with this project. In summary:"),
        bullet("Install Python 3.9+ and the packages listed in requirements.txt (pip install -r requirements.txt)"),
        bullet("Run the pipeline with: python src/train.py"),
        bullet("All charts and metrics are automatically saved to the outputs/ folder"),

        h1("10. Group Members and GitHub Repositories"),
        p("Each group member created their own GitHub repository and uploaded a copy of the project code. Links are provided below."),
        membersTable(),

        h1("11. References"),
        p("Kaggle. \"SMS Spam Collection Dataset.\" https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset"),
        p("Almeida, T. A., Hidalgo, J. M. G., and Yamakami, A. \"Contributions to the Study of SMS Spam Filtering: New Collection and Results.\" Proceedings of the 2011 ACM Symposium on Document Engineering, 2011."),
        p("Pedregosa, F., et al. \"Scikit-learn: Machine Learning in Python.\" Journal of Machine Learning Research, 12, 2011, pp. 2825-2830."),
      ],
    },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync("Group_Project_Report.docx", buf);
  console.log("Report written.");
});
