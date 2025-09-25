# TF-IDF Search Engine for Historical Texts (Python)

---

## Project Summary

This project implements a **search engine using TF-IDF** on a corpus of US Presidential Inaugural Addresses. It demonstrates:

* Text preprocessing: tokenization, stopword removal, and stemming.
* TF-IDF computation and normalization.
* Inverted index construction for fast term-based retrieval.
* Ranked document search using cosine similarity approximation with query vectors.
* Quick inspection of term IDF and document TF-IDF weights.

---

## Project Structure

```
tfidf-search-historical-texts/
├── README.md                    # Project description
├── project.py                    # Main Python code
├── US_Inaugural_Addresses/       # Corpus of text documents
├── test_documents/               # Optional test files
└── venv/                         # Python virtual environment
```

---

## Requirements

* Python 3.8+
* NLTK library
* Standard Python libraries: `os`, `math`, `collections`, `operator`, `time`

Install NLTK stopwords if needed:

```bash
pip install nltk
```

---

## How the Code Works

### 1. Preprocessing

* Loads each text document from `US_Inaugural_Addresses`.
* Converts to lowercase.
* Tokenizes words using regex.
* Removes stopwords.
* Applies Porter stemming.
* Counts term frequencies for each document.

### 2. TF-IDF Computation

* Computes document frequency for each term.
* Computes IDF: `idf = log10(N / df)` where `N` = number of documents.
* Computes TF-IDF vector for each document:

  ```
  ```

tfidf = (1 + log10(tf)) \* idf

````
- Normalizes each TF-IDF vector.

### 3. Inverted Index
- Builds a postings list mapping terms → documents with TF-IDF scores.
- Creates **ranked lists** for each term (sorted by score).

### 4. Querying
- Input a text query.
- Tokenize and stem the query.
- Compute query vector.
- Compute document scores based on top-10 postings per query term.
- Return **best matching document** and score.

---

## Usage

Run the search engine:

```bash
python project.py
````

Sample queries included in the code:

```python
query("executive power")
query("foreign government")
query("public rights")
query("people government")
query("states laws")
```

You can also inspect IDF and TF-IDF weights:

```python
getidf("constitution")
getweight("19_lincoln_1861.txt", "states")
```

---

## Potential Improvements

* Use **larger datasets** or combine with web scraping.
* Store TF-IDF vectors in **sparse matrix formats** for efficiency.
* Implement **ranking algorithms** beyond TF-IDF (e.g., BM25).
* Use **vectorized libraries** like `scikit-learn` for faster computation.

---

## Author & License

Created by Yashwin Bangalore Subramani
