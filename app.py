"""
Aplikasi rekomendasi produk berbasis ulasan (reviews)
File: product_recommender.py

Deskripsi singkat:
- CLI + optional minimal HTTP server mode
- Membaca file CSV berisi kolom: product_id, product_name, review_text, (opsional) rating
- Jika file tidak diberikan, script akan membuat dataset contoh kecil
- Menggabungkan semua ulasan per produk, melakukan preprocessing teks (tokenize, stopwords, lemmatize), membuat TF-IDF, lalu menghitung kemiripan kosinus antar produk.
- Rekomendasi: untuk product_id atau nama produk, k produk serupa (berdasarkan ulasan)

Cara pakai (VS Code):
1. Buat virtualenv: python -m venv .venv
2. Aktifkan venv (.venv\Scripts\activate pada Windows, source .venv/bin/activate pada macOS/Linux)
3. Install dependensi: pip install -r requirements.txt
   (lihat juga bagian REQUIREMENTS di bawah)
4. Contoh menjalankan:
   - Mode CLI: python product_recommender.py --data reviews.csv --query "Wireless Mouse" --top 5
   - Membuat dataset contoh: python product_recommender.py --make-sample
   - Jalankan server web minimal (opsional): python product_recommender.py --serve --port 8501

REQUIREMENTS (simpan sebagai requirements.txt):

pandas
scikit-learn
nltk
flask
tqdm

(note: flask hanya diperlukan kalau ingin mode --serve)

Catatan: pertama kali menjalankan, script akan mengunduh beberapa data NLTK secara otomatis (stopwords, wordnet, punkt).

"""

import argparse
import os
import sys
import math
from typing import Optional, List

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from tqdm import tqdm

# Lazy NLTK resource downloader
def ensure_nltk_resources():
    try:
        stopwords.words('english')
    except LookupError:
        print('Mengunduh NLTK stopwords...')
        nltk.download('stopwords')
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print('Mengunduh punkt...')
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        print('Mengunduh wordnet...')
        nltk.download('wordnet')


def make_sample_dataset(path: str = 'sample_reviews.csv', n_products: int = 8):
    """Membuat dataset contoh kecil untuk testing"""
    products = [
        (1, 'Wireless Mouse'),
        (2, 'Gaming Keyboard'),
        (3, 'Noise Cancelling Headphones'),
        (4, 'USB-C Charger 65W'),
        (5, '1080p Webcam'),
        (6, 'Bluetooth Speaker'),
        (7, 'Laptop Stand'),
        (8, 'External SSD 1TB')
    ]

    reviews = []
    # contoh ulasan per produk -- dibuat sederhana agar model dapat bekerja tanpa data nyata
    example_texts = {
        1: [
            'Great wireless mouse, comfortable grip and long battery life',
            'Accurate sensor, works well on glass with included pad',
            'Small and light, easy to carry but buttons feel cheap'
        ],
        2: [
            'Mechanical keys are tactile and satisfying',
            'RGB lighting is bright and software is good',
            'Some keys stick after heavy use'
        ],
        3: [
            'Excellent noise cancellation, perfect for flights',
            'Battery lasts all week with moderate use',
            'A bit tight on ears after long sessions'
        ],
        4: [
            'Charges my laptop quickly, compact brick',
            'Gets hot under heavy load but works fine',
            'Cable quality could be improved'
        ],
        5: [
            'Crystal clear image for video calls',
            'Auto focus sometimes hunts',
            'Great low-light performance'
        ],
        6: [
            'Loud and pleasant sound for the size',
            'Battery drains fast at high volume',
            'Pairs quickly with phone'
        ],
        7: [
            'Solid build and nice angle for typing',
            'Foldable and portable',
            'A bit wobbly on uneven desks'
        ],
        8: [
            'Super fast transfer speeds',
            'Small and durable, great for travel',
            'Gets warm during large file transfers'
        ]
    }

    for pid, pname in products[:n_products]:
        for i, txt in enumerate(example_texts.get(pid, ['Good product'])):
            reviews.append({'product_id': pid, 'product_name': pname, 'review_text': txt, 'rating': None})

    df = pd.DataFrame(reviews)
    df.to_csv(path, index=False)
    print(f"Sample dataset dibuat -> {path} (rows: {len(df)})")
    return path


def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File tidak ditemukan: {csv_path}")
    df = pd.read_csv(csv_path)
    required_cols = {'product_id', 'product_name', 'review_text'}
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(f"CSV harus memiliki kolom: {required_cols}. Kolom yang ada: {df.columns.tolist()}")
    return df


def preprocess_text_series(texts: List[str]) -> List[str]:
    ensure_nltk_resources()
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()

    cleaned = []
    for doc in texts:
        if not isinstance(doc, str):
            doc = ''
        tokens = word_tokenize(doc.lower())
        tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
        lemmas = [lemmatizer.lemmatize(t) for t in tokens]
        cleaned.append(' '.join(lemmas))
    return cleaned


class ProductRecommender:
    def __init__(self):
        self.df_products = None  # DataFrame per product aggregated
        self.tfidf = None
        self.tfidf_matrix = None
        self.vectorizer = None

    def fit(self, reviews_df: pd.DataFrame, text_col: str = 'review_text'):
        # Gabungkan semua review per product menjadi satu dokumen
        grouped = reviews_df.groupby(['product_id', 'product_name'])[text_col].apply(lambda x: ' '.join(x.astype(str))).reset_index()
        grouped = grouped.rename(columns={text_col: 'all_reviews'})
        grouped['cleaned'] = preprocess_text_series(grouped['all_reviews'].tolist())

        self.df_products = grouped
        # TF-IDF
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df_products['cleaned'])
        print('TF-IDF matrix shape:', self.tfidf_matrix.shape)

    def recommend_by_product_id(self, product_id: int, top_n: int = 5) -> List[dict]:
        if self.tfidf_matrix is None:
            raise RuntimeError('Model belum dilatih. Panggil fit() terlebih dahulu.')
        # cari index produk
        df = self.df_products
        matches = df.index[df['product_id'] == product_id].tolist()
        if not matches:
            raise ValueError(f'product_id {product_id} tidak ditemukan di data')
        idx = matches[0]
        cosine_similarities = linear_kernel(self.tfidf_matrix[idx:idx+1], self.tfidf_matrix).flatten()
        related_docs_indices = cosine_similarities.argsort()[::-1]
        # lewati produk itu sendiri
        related_docs_indices = [i for i in related_docs_indices if i != idx]
        results = []
        for i in related_docs_indices[:top_n]:
            results.append({
                'product_id': int(self.df_products.iloc[i]['product_id']),
                'product_name': self.df_products.iloc[i]['product_name'],
                'score': float(cosine_similarities[i])
            })
        return results

    def recommend_by_product_name(self, product_name: str, top_n: int = 5) -> List[dict]:
        # temukan produk dengan nama paling cocok (case-insensitive includes)
        df = self.df_products
        mask = df['product_name'].str.contains(product_name, case=False, na=False)
        if mask.sum() == 0:
            # coba mencari kemiripan nama menggunakan simple ratio
            # fallback: pilih produk dengan shortest edit distance (basic)
            candidates = df['product_name'].tolist()
            best = None
            best_score = math.inf
            for i, cand in enumerate(candidates):
                # simple distance: number of differing chars (not optimal but fast)
                score = sum(1 for a,b in zip(cand.lower(), product_name.lower()) if a!=b) + abs(len(cand)-len(product_name))
                if score < best_score:
                    best_score = score
                    best = i
            idx = best
        else:
            idx = df[mask].index[0]
        return self.recommend_by_product_id(int(df.iloc[idx]['product_id']), top_n=top_n)


def run_cli(args):
    if args.make_sample:
        path = make_sample_dataset(args.data if args.data else 'sample_reviews.csv')
        print('Sample dataset dibuat:', path)
        return

    if not args.data:
        print('Error: --data is required kecuali jika --make-sample diberikan')
        return

    df = load_data(args.data)
    rec = ProductRecommender()
    rec.fit(df)

    if args.query:
        print(f"Mencari rekomendasi untuk query nama produk: {args.query}\n")
        results = rec.recommend_by_product_name(args.query, top_n=args.top)
        print_results(results)
    elif args.product_id is not None:
        print(f"Mencari rekomendasi untuk product_id: {args.product_id}\n")
        results = rec.recommend_by_product_id(args.product_id, top_n=args.top)
        print_results(results)
    else:
        print('Tidak ada query; gunakan --query atau --product-id untuk meminta rekomendasi')


def print_results(results: List[dict]):
    if not results:
        print('Tidak ada rekomendasi ditemukan.')
        return
    print('Rekomendasi:')
    for r in results:
        print(f"- [{r['product_id']}] {r['product_name']} (score: {r['score']:.4f})")


# Minimal Flask app untuk demo (opsional)
def run_flask_server(rec: ProductRecommender, port: int = 8501):
    try:
        from flask import Flask, request, render_template_string
    except Exception:
        print('Flask tidak terinstall. Install flask jika ingin menggunakan mode --serve')
        return

    app = Flask(__name__)

    TEMPLATE = '''
    <!doctype html>
    <html>
      <head>
        <meta charset="utf-8">
        <title>Product Recommender</title>
        <style>
          body { font-family: Arial, sans-serif; max-width: 800px; margin: 2rem auto; }
          input, button { padding: 0.5rem; font-size: 1rem; }
          .item { margin: .5rem 0; padding: .5rem; border-bottom: 1px solid #eee; }
        </style>
      </head>
      <body>
        <h2>Product Recommender (based on reviews)</h2>
        <form method="get" action="/">
          <input name="q" placeholder="Masukkan nama produk (contoh: Wireless Mouse)" size="50">
          <button type="submit">Cari</button>
        </form>
        {% if query %}
          <h3>Hasil untuk: {{query}}</h3>
          {% if results %}
            {% for r in results %}
              <div class="item"> <strong>[{{r.product_id}}] {{r.product_name}}</strong><br>score: {{"%.4f"|format(r.score)}}</div>
            {% endfor %}
          {% else %}
            <p>Tidak ada hasil.</p>
          {% endif %}
        {% endif %}
      </body>
    </html>
    '''

    @app.route('/')
    def index():
        q = request.args.get('q', '')
        results = None
        if q:
            try:
                results = rec.recommend_by_product_name(q, top_n=8)
            except Exception as e:
                results = []
        return render_template_string(TEMPLATE, query=q, results=results)

    print(f'Running Flask server on http://127.0.0.1:{port} - open in browser')
    app.run(port=port)


def main():
    parser = argparse.ArgumentParser(description='Product recommender berbasis ulasan (reviews)')
    parser.add_argument('--data', type=str, help='Path ke CSV berisi reviews (columns: product_id, product_name, review_text[, rating])')
    parser.add_argument('--query', type=str, help='Nama produk untuk dicari rekomendasinya (substring match)')
    parser.add_argument('--product-id', type=int, help='product_id untuk dicari rekomendasinya')
    parser.add_argument('--top', type=int, default=5, help='Jumlah rekomendasi yang diinginkan')
    parser.add_argument('--make-sample', action='store_true', help='Buat sample dataset CSV dan keluar')
    parser.add_argument('--serve', action='store_true', help='Jalankan server web minimal (Flask)')
    parser.add_argument('--port', type=int, default=8501, help='Port untuk server web (jika --serve)')
    args = parser.parse_args()

    if args.make_sample:
        make_sample_dataset(args.data if args.data else 'sample_reviews.csv')
        return

    if not args.data and not args.serve:
        print('ERROR: --data required (atau gunakan --make-sample untuk membuat contoh). Gunakan --help untuk info lebih lanjut.')
        return

    if args.serve and not args.data:
        # allow serve with sample data
        print('Tidak ada data diberikan, membuat sample dataset sementara untuk demo...')
        sample = make_sample_dataset('sample_reviews.csv')
        args.data = sample

    if args.data:
        df = load_data(args.data)
        rec = ProductRecommender()
        rec.fit(df)

        if args.serve:
            run_flask_server(rec, port=args.port)
        else:
            run_cli(args)


if __name__ == '__main__':
    main()
