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

# Try to load the CSV, but continue if it fails
try:
    df = pd.read_csv('uae_used_cars_10k.csv').iloc[:, 1:]
    df['docno'] = range(len(df))
    df['docno'] = df['docno'].astype(str)
except FileNotFoundError:
    print("Warning: uae_used_cars_10k.csv not found. Creating empty dataframe.")
    df = pd.DataFrame({'docno': [], 'Description': [], 'processed_desc': []})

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

if len(df) > 0:
    df['processed_desc'] = df['Description'].apply(process_text)
else:
    df['processed_desc'] = []

# Skip PyTerrier Java init for now - it causes network timeouts
index = None
print("PyTerrier indexing disabled due to network issues. App will run basic search only.")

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

        # Simple search without PyTerrier (no Java needed)
        start_time = time()

        tfidf_results = []
        bm25_results = []

        if ranking_model in ["TF-IDF", "Both"] and query.strip():
            # Simple text search
            query_lower = query.lower()
            for idx, row in df.iterrows():
                text = str(row.get('Description', '')).lower()
                if query_lower in text:
                    tfidf_results.append({
                        'Model': row.get('Model', 'N/A'),
                        'Description': row.get('Description', ''),
                        'score': 0.5
                    })

        if ranking_model in ["BM25", "Both"] and query.strip():
            # Simple text search
            query_lower = query.lower()
            for idx, row in df.iterrows():
                text = str(row.get('Description', '')).lower()
                if query_lower in text:
                    bm25_results.append({
                        'Model': row.get('Model', 'N/A'),
                        'Description': row.get('Description', ''),
                        'score': 0.5
                    })

        end_time = time()
        search_time = end_time - start_time
        results_tfidf = tfidf_results
        results_bm25 = bm25_results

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
