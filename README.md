# Intelligent Candidate Discovery

Intelligent Candidate Discovery is a small prototype for ranking and shortlisting candidates against a job description using semantic matching (TF-IDF cosine similarity), skill overlap, experience fit, recency, and activity signals.

**Features:**
- **Semantic matching:** TF-IDF with 1-2 grams and cosine similarity.
- **Skill overlap:** Simple token overlap between job description and candidate text.
- **Experience fit:** Exponential penalty for gaps between required and candidate years.
- **Recency & activity:** Recency decay and normalized activity scoring.

**Requirements:**
- Python 3.8+
- numpy
- pandas
- scikit-learn

You can install the Python dependencies with:

```bash
pip install numpy pandas scikit-learn
```

**Quickstart:**

- Run the example script to produce a ranked shortlist printed to the console:

```bash
python offcampus.py
```

- Or import the `rank_candidates` function from `offcampus.py` in your own code:

```python
from offcampus import rank_candidates, RankingWeights

# prepare your `job_description` (str) and `candidates` (pandas.DataFrame)
ranked = rank_candidates(job_description, candidates)
```

**Project layout:**
- `offcampus.py` — main module (contains ranking utilities and example dataset).
- `README.md` — this file.

**Notes & next steps:**
- The current script uses TF-IDF for semantic similarity; for production-grade matching replace with embeddings (e.g., sentence-transformers) for better semantic capture.
- Consider persisting results or exposing a minimal CLI/API if you plan to integrate into pipelines.

**License:**
Add a license of your choice (e.g., MIT) or keep proprietary.

**Contact / Contributing:**
Open an issue or submit a PR with improvements.
