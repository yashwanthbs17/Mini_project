# ProjectSim - Hybrid NLP Project Topic Similarity Checker
BIS586 Mini Project (BIT, ISE, 2026-27). Implements the Phase I synopsis: 

`S = α · S_sem + (1 − α) · S_lex`  
S_sem = cosine of Sentence-BERT (all-MiniLM-L6-v2) embeddings · S_lex = TF-IDF cosine (unigrams + bigrams, generic words down-weighted)

| S | Verdict | Cover-sheet decision |
|---|---|---|
| < 0.65 | Not Similar | Accept |
| 0.65 – < 0.85 | Needs Review | Modify |
| ≥ 0.85 | Similar | Reject |

α starts at 0.65 and the bands are the synopsis' initial values; both can be tuned from the Analytics page.

## Setup (Windows 10/11 or Ubuntu 22.04, Python 3.10+, no GPU)
```
python -m venv venv
venv\Scripts\activate          # Ubuntu: source venv/bin/activate
pip install -r requirements.txt
python warmup.py               # once, needs internet: downloads WordNet + the SBERT model (~90 MB)
streamlit run app.py
```
Lighter install on a CPU-only laptop: `pip install torch --index-url https://download.pytorch.org/whl/cpu` before the line above.
If the model cannot be loaded the app still runs in **lexical-only mode** (a banner says so).

## Pages
1. **Check Similarity** - title + optional abstract → top-5 matches with hybrid / semantic / lexical scores, shared terms, verdict, score formula worked out, guide's Accept / Modify / Reject decision (logged; accepted titles can be added to the database).
2. **Add Project** - add one title (blocked if flagged Similar unless overridden), bulk-import a CSV (`title`, `academic_year`, `abstract`), browse / search / delete / export the corpus.
3. **Analytics** - corpus charts, submission log, and **Evaluation**: TF-IDF-only vs SBERT-only vs hybrid (accuracy, macro P/R/F1, flagged P/R/F1), α sweep, band tuning, confusion matrix, misclassified pairs. "Apply suggested settings" saves α and bands.

## Layout
```
app.py                  Streamlit UI (3 pages)
projectsim/             preprocess.py  lexical.py  semantic.py  fusion.py  engine.py  db.py  evaluate.py  config.py
data/                   bit_ise_projects_2019_2025.csv (179 titles, seeds the SQLite DB)
                        validation_pairs.csv (72 DRAFT labelled pairs - see below)
tests/                  python tests/test_pipeline.py   python tests/test_app.py
warmup.py  run_eval.py  one-time setup / command-line evaluation
```
Embeddings are computed once and cached in SQLite (`projects.emb`); only new or edited titles are re-encoded.

## Before you report results
* `validation_pairs.csv` labels were **drafted by an AI assistant**, not faculty. Have your guide / 2 faculty relabel the `label` column (Similar / Needs Review / Not Similar), delete the DRAFT note in `label_source`, then re-run Evaluation. Add more pairs; 150+ is better.
* Bands and α are starting values. Calibrate on faculty labels (Analytics → Evaluation).
* The corpus is titles only; adding abstracts (Add Project → bulk CSV `abstract` column) improves both matchers.
