import os
import ssl
import time
import operator
from math import log10, sqrt
from collections import defaultdict, Counter

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from nltk.stem.porter import PorterStemmer

nltk.download('stopwords')

corpus_dir = r"C:\\Users\\yashw\\OneDrive\\Documents\\UTA_PROJECTS\\Data_Mining\\Proj_1\\DataMining_Proj-1\\US_Inaugural_Addresses"
preprocessed_docs = {}
stemmer = PorterStemmer()
tokenizer = RegexpTokenizer(r'[a-zA-Z]+')
stop_words = set(stopwords.words('english'))

doc_count = len([file for file in os.listdir(corpus_dir) if file.endswith('.txt')])
doc_freq = defaultdict(int)
idf_values = {}
tfidf_weights = defaultdict(lambda: defaultdict(float))
ranked_terms = {}
term_postings = {}

def load_documents():
    for file_name in os.listdir(corpus_dir):
        if file_name.endswith('.txt'):
            with open(os.path.join(corpus_dir, file_name), "r", encoding='windows-1252') as file:
                content = file.read().lower()
                words = tokenizer.tokenize(content)
                words = [stemmer.stem(word) for word in words if word not in stop_words]
                preprocessed_docs[file_name] = Counter(words)


def getidf(term):
    stemmed_term = stemmer.stem(term)
    return idf_values.get(stemmed_term, -1)

def getweight(doc_name, term):
    stemmed_term = stemmer.stem(term.lower())
    return tfidf_weights.get(doc_name, {}).get(stemmed_term, 0)

def create_postings():
    for file_name, tfidf_vector in tfidf_weights.items():
        for word, score in tfidf_vector.items():
            term_postings.setdefault(word, {})[file_name] = score
    for word in idf_values:
        ranked_terms[word] = sorted(term_postings[word].items(), key=operator.itemgetter(1), reverse=True)


def query(query_text):
    query_tokens = [stemmer.stem(word) for word in tokenizer.tokenize(query_text.lower()) if word not in stop_words]
    query_vector = Counter(query_tokens)
    query_tfidf = {}
    norm_factor = 0
    for word, freq in query_vector.items():
        query_vector[word] = 1 + log10(freq)
        norm_factor += query_vector[word] ** 2
    if norm_factor > 0:
        for word in query_vector:
            query_vector[word] /= sqrt(norm_factor)
    query_tfidf = query_vector
    doc_scores, upper_bounds, term_presence = {}, {}, {}

    for term in query_tfidf:
        top_docs = ranked_terms.get(term, [])[:10]
        if not top_docs:
            continue
        tenth_weight = top_docs[-1][1] if len(top_docs) == 10 else 0

        for doc, weight in top_docs:
            if doc not in doc_scores:
                doc_scores[doc] = upper_bounds[doc] = 0
                term_presence[doc] = set()
            doc_scores[doc] += weight * query_tfidf[term]
            upper_bounds[doc] += weight * query_tfidf[term]
            term_presence[doc].add(term)

        for doc in doc_scores:
            if term not in term_presence[doc]:
                upper_bounds[doc] += tenth_weight * query_tfidf[term]

    if not doc_scores:
        return ("None", 0)
    best_match, best_score = max(doc_scores.items(), key=operator.itemgetter(1))
    best_upper_bound = upper_bounds[best_match]

    for doc, ub_score in upper_bounds.items():
        if doc != best_match and best_score < ub_score:
            return ("fetch more", 0)

    return (best_match, best_score)

# Main Function
if __name__ == '__main__':
    start_time = time.time()
    load_documents()
    
    for file_name, term_freq in preprocessed_docs.items():
        for word in set(term_freq):
            doc_freq[word] += 1

    for word, df in doc_freq.items():
        idf_values[word] = log10(doc_count / df)

    for file_name, term_freq in preprocessed_docs.items():
        norm_factor = 0
        tfidf_weights[file_name] = defaultdict(float)
        for word, freq in term_freq.items():
            if word in idf_values:
                tfidf = (1 + log10(freq)) * idf_values[word]
                tfidf_weights[file_name][word] = tfidf
                norm_factor += tfidf ** 2
        norm_factor = sqrt(norm_factor)
        if norm_factor > 0:
            for word in tfidf_weights[file_name]:
                tfidf_weights[file_name][word] /= norm_factor

    create_postings()
    end_time = time.time()

    print("%.12f" % getidf('british'))
    print("%.12f" % getidf('union'))
    print("%.12f" % getidf('dollar'))
    print("%.12f" % getidf('constitution'))
    print("%.12f" % getidf('power'))
    print("--------------")
    print("%.12f" % getweight('19_lincoln_1861.txt','states'))
    print("%.12f" % getweight('07_madison_1813.txt','war'))
    print("%.12f" % getweight('05_jefferson_1805.txt','false'))
    print("%.12f" % getweight('22_grant_1873.txt','proposition'))
    print("%.12f" % getweight('16_taylor_1849.txt','duties'))
    print("--------------")
    print("(%s, %.12f)" % query("executive power"))
    print("(%s, %.12f)" % query("foreign government"))
    print("(%s, %.12f)" % query("public rights"))
    print("(%s, %.12f)" % query("people government"))
    print("(%s, %.12f)" % query("states laws"))