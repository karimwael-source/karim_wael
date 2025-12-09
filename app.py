from flask import Flask, render_template, request
import pandas as pd
import nltk
import re
import os
import pyterrier as pt
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sentence_transformers import SentenceTransformer
import torch
from time import time
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error

# Get the directory where app.py is located
basedir = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, 
            template_folder=os.path.join(basedir, 'templates'),
            static_folder=os.path.join(basedir, 'static'))

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

index_path = r'C:\Users\HD  TECH\Desktop\final_2011\projectIndex'

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Don't load BERT at startup - it will be loaded on-demand if needed
bert_model = None

df = pd.read_csv('uae_used_cars_10k.csv').iloc[:, 1:]
df['docno'] = range(len(df))
df['docno'] = df['docno'].astype(str)

def process_text(desc):
    if pd.isna(desc):
        return ""
    text = re.sub("[^a-z]+", " ", str(desc).lower())
    words = word_tokenize(text)
    final_words = [
        lemmatizer.lemmatize(lemmatizer.lemmatize(lemmatizer.lemmatize(word, pos='n'), pos='v'), pos='a')
        for word in words if word not in stop_words and len(word) > 1
    ]
    return " ".join(final_words)

df['processed_desc'] = df['Description'].apply(process_text)

if not pt.java.started():
    pt.java.init()

# Indexing
if os.path.exists(index_path) and os.listdir(index_path):
    index = pt.IndexFactory.of(index_path)
else:
    indexer = pt.IterDictIndexer(index_path, overwrite=True)
    docs = [{'docno': str(row['docno']), 'text': row['processed_desc']} for _, row in df.iterrows()]
    index_ref = indexer.index(docs)
    index = pt.IndexFactory.of(index_ref)

@app.route('/', methods=['GET', 'POST'])
def home():
    results_tfidf = []
    results_bm25 = []
    expanded_query = ""
    search_time = None
    accuracy = None
    f1 = None
    mse = None

    if request.method == 'POST':
        query = request.form.get('query', '')
        ranking_model = request.form.get('model', 'TF-IDF')
        use_expansion = request.form.get('expansion') == 'on'
        final_query = query

        tfidf_retr = pt.terrier.Retriever(index, wmodel="TF_IDF", num_results=25)
        bm25_retr = pt.terrier.Retriever(index, wmodel="BM25", num_results=25)

        start_time = time()

        tfidf_results = pd.DataFrame()
        bm25_results = pd.DataFrame()

        if ranking_model in ["TF-IDF", "Both"] and query.strip():
            tfidf_results = tfidf_retr.search(final_query)
            tfidf_results['docno'] = tfidf_results['docno'].astype(str)
            tfidf_results = pd.merge(df, tfidf_results, on='docno', how='inner')
            results_tfidf = tfidf_results[['Model', 'Description', 'score']].to_dict(orient='records')

        if ranking_model in ["BM25", "Both"] and query.strip():
            bm25_results = bm25_retr.search(final_query)
            bm25_results['docno'] = bm25_results['docno'].astype(str)
            bm25_results = pd.merge(df, bm25_results, on='docno', how='inner')
            results_bm25 = bm25_results[['Model', 'Description', 'score']].to_dict(orient='records')

        end_time = time()
        search_time = end_time - start_time

        processed_query = process_text(query)
        query_words = set(processed_query.split())

        if not query_words:
            accuracy = f1 = mse = None
        else:
            true_labels = [
                1 if any(word in desc.split() for word in query_words) else 0
                for desc in df['processed_desc'].tolist()
            ]

            if ranking_model == "BM25":
                retrieved_docs = bm25_results['docno'].tolist()
            elif ranking_model == "TF-IDF":
                retrieved_docs = tfidf_results['docno'].tolist()
            else:
                retrieved_docs = list(set(bm25_results['docno'].tolist()) | set(tfidf_results['docno'].tolist()))

            pred_labels = [
                1 if str(i) in retrieved_docs else 0
                for i in range(len(df))
            ]

            if sum(true_labels) == 0 and sum(pred_labels) == 0:
                accuracy = 1.0
                f1 = 1.0
                mse = 0.0
            else:
                accuracy = accuracy_score(true_labels, pred_labels)
                f1 = f1_score(true_labels, pred_labels, average='binary')
                mse = mean_squared_error(true_labels, pred_labels)

    return render_template(
        'index.html',
        results_tfidf=results_tfidf,
        results_bm25=results_bm25,
        expanded_query=expanded_query,
        search_time=search_time,
        accuracy=accuracy,
        f1=f1,
        mse=mse
    )

if __name__ == '__main__':
    app.run(debug=True)
