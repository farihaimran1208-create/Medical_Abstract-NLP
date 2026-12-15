# Medical Abstract Classification (Multiclass NLP + Streamlit)

**Fariha Imran · FA24-BBD-027 · COMSATS University Islamabad, Lahore Campus**

Classifies a medical abstract into one of five categories: Neoplasms, Digestive system diseases, Nervous system diseases, Cardiovascular diseases, General pathological conditions.

## Links
- Dataset: https://github.com/sebischair/Medical-Abstracts-TC-Corpus (see `dataset/DATASET_SOURCE.md`)
- Deployed app: **ADD YOUR STREAMLIT URL HERE after deploying (steps below)**
- GitHub repository: **ADD YOUR REPO URL HERE after pushing (steps below)**

## Method
1. **Pre-processing** – lower-case, remove symbols, collapse whitespace.
2. **Features** – TF-IDF unigrams (`min_df=2`, `max_df=0.9`, sublinear TF, English stop-words).
3. **Models compared** – Complement Naive Bayes, Logistic Regression, Linear SVM.
4. **Evaluation** – stratified 80/20 split of `train.dat` (`random_state=42`). `test.dat` has no labels, so it cannot be scored; predictions for it are exported to `results/test_predictions.csv`.
5. **Final model** – best model by macro-F1, re-fitted on all labelled data and saved with joblib.

## Results (20 % hold-out of the labelled data)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| **Complement Naive Bayes** | **0.592** | **0.578** |
| Linear SVM | 0.586 | 0.566 |
| Logistic Regression | 0.567 | 0.548 |

Neoplasms (F1 0.74) and Cardiovascular (0.70) are easiest; "General pathological conditions" is hardest (recall 0.34) because it overlaps with every other class. Full report: `results/classification_report.txt`, `results/metrics.json`, `results/confusion_matrix.png`.

Note: the model was chosen on the same hold-out set, so the figures are slightly optimistic. Hyper-parameters were tuned by hand on that split.

## Project structure
```
dataset/    train.dat, test.dat, DATASET_SOURCE.md
code/       train.py (reproducible pipeline), medical_abstract_classification.ipynb (executed notebook)
model/      tfidf_vectorizer.joblib, classifier.joblib
results/    metrics, report, confusion matrix, charts, test_predictions.csv
app/        app.py (Streamlit)        streamlit_app.py = entry point for deployment
slides/     Medical_Abstract_Classification.pptx
```

## Run locally
```bash
pip install -r requirements.txt matplotlib seaborn jupyter   # last three only for training/notebook
python code/train.py              # re-trains and rewrites model/ and results/
streamlit run streamlit_app.py    # launches the app
```
The saved models were built with scikit-learn 1.9.1 (pinned in `requirements.txt`); re-run `train.py` if you use another version.

## Deploy and publish
**GitHub**
```bash
git init && git add . && git commit -m "NLP semester project"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```
**Streamlit Community Cloud** (free): sign in at https://share.streamlit.io with GitHub → *Create app* → pick the repo, branch `main`, main file `streamlit_app.py` → *Deploy*. Paste the resulting URL into the Links section above and into your submission.

*For educational use only – not for clinical decisions.*
