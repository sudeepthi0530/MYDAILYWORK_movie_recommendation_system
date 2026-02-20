"""
gui_app_extended.py
Content-based recommender desktop app with:
 - autocomplete search (combobox)
 - poster display (from TMDB)
 - movie overview (description)
 - creates/loads movies.pkl and similarity.pkl automatically

Place this file in the same folder as your MovieDataset folder.
"""

import os
import ast
import pickle
import requests
from io import BytesIO
from functools import lru_cache

import pandas as pd
import numpy as np
from PIL import Image, ImageTk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import tkinter as tk
from tkinter import ttk, messagebox

# ---------- Configuration ----------
DATA_FOLDER = "MovieDataset"              # your dataset folder
MOVIES_CSV = os.path.join(DATA_FOLDER, "tmdb_5000_movies.csv")
CREDITS_CSV = os.path.join(DATA_FOLDER, "tmdb_5000_credits.csv")

PICKLE_MOVIES = "movies.pkl"
PICKLE_SIM = "similarity.pkl"

TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w300"  # poster size w300 (good for UI)
# -----------------------------------

# ---------- Utilities for preprocessing ----------
def safe_eval(x):
    try:
        return ast.literal_eval(x)
    except Exception:
        return []

def convert_genres(obj):
    return [d.get("name", "").replace(" ", "") for d in safe_eval(obj)]

def convert_keywords(obj):
    return [d.get("name", "").replace(" ", "") for d in safe_eval(obj)]

def convert_cast(obj):
    L = []
    count = 0
    for d in safe_eval(obj):
        if count < 3:
            L.append(d.get("name", "").replace(" ", ""))
            count += 1
        else:
            break
    return L

def fetch_director(obj):
    for d in safe_eval(obj):
        if d.get("job") == "Director":
            return [d.get("name", "").replace(" ", "")]
    return []

# ---------- Build or load model ----------
def build_or_load_model():
    # If pickles exist, load them
    if os.path.exists(PICKLE_MOVIES) and os.path.exists(PICKLE_SIM):
        movies = pd.read_pickle(PICKLE_MOVIES)
        similarity = pickle.load(open(PICKLE_SIM, "rb"))
        print("Loaded movies.pkl and similarity.pkl")
        return movies, similarity

    # Else create them (this may take some seconds)
    print("Building model from CSV files...")

    # Load CSVs
    movies = pd.read_csv(MOVIES_CSV)
    credits = pd.read_csv(CREDITS_CSV)
    # Merge on title (dataset matches)
    movies = movies.merge(credits, on='title')

    # Keep useful columns (some datasets name movie id as 'id' or 'movie_id')
    # use whichever exists
    if 'movie_id' in movies.columns:
        id_col = 'movie_id'
    elif 'id' in movies.columns:
        id_col = 'id'
        movies.rename(columns={'id': 'movie_id'}, inplace=True)
    else:
        movies['movie_id'] = movies.index
        id_col = 'movie_id'

    movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew', 'poster_path']]

    # Preprocess columns
    movies['overview'] = movies['overview'].fillna('').astype(str)

    movies['genres'] = movies['genres'].apply(convert_genres)
    movies['keywords'] = movies['keywords'].apply(convert_keywords)
    movies['cast'] = movies['cast'].apply(convert_cast)
    movies['crew'] = movies['crew'].apply(fetch_director)

    # Create tags
    movies['tags'] = movies['overview'].apply(lambda x: x.split()) + \
                     movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

    # Convert tags list to string for vectorizer
    movies['tags_string'] = movies['tags'].apply(lambda x: " ".join(x)).str.lower()

    # Vectorize
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(movies['tags_string']).toarray()

    # Similarity
    similarity = cosine_similarity(vectors)

    # Save pickles for faster startup next time
    movies.to_pickle(PICKLE_MOVIES)
    pickle.dump(similarity, open(PICKLE_SIM, "wb"))
    print("Saved movies.pkl and similarity.pkl — model built.")

    return movies, similarity

# ---------- Recommendation function ----------
def recommend_titles(movies_df, similarity_mat, movie_name, top_k=5):
    movie_name = movie_name.strip().lower()
    # safe check - titles lower
    titles_lower = movies_df['title'].str.lower()
    if movie_name not in list(titles_lower):
        return None
    idx = titles_lower[titles_lower == movie_name].index[0]
    distances = similarity_mat[idx]
    # get top indices
    indices_scores = sorted(list(enumerate(distances)), key=lambda x: x[1], reverse=True)
    recommended = []
    for i, score in indices_scores[1: top_k+1]:
        rec = {
            'title': movies_df.iloc[i]['title'],
            'overview': movies_df.iloc[i]['overview'],
            'poster_path': movies_df.iloc[i].get('poster_path', None)
        }
        recommended.append(rec)
    return recommended

# ---------- Poster download cache ----------
@lru_cache(maxsize=256)
def fetch_poster_image(poster_path):
    if not isinstance(poster_path, str) or poster_path.strip() == '' or poster_path is np.nan:
        return None
    url = TMDB_IMAGE_BASE + poster_path
    try:
        resp = requests.get(url, timeout=6)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGBA")
        return img
    except Exception:
        return None

# ---------- GUI ----------
class MovieRecommenderApp:
    def _init_(self, root, movies, similarity):
        self.root = root
        self.root.title("Movie Recommender")
        self.root.geometry("760x520")
        self.root.configure(bg="#f5f5f5")
        self.movies = movies
        self.similarity = similarity

        self._build_ui()

    def _build_ui(self):
        # Title
        label = tk.Label(self.root, text="Movie Recommendation System", font=("Helvetica", 18, "bold"), bg="#f5f5f5")
        label.pack(pady=(12,8))

        # Frame for search
        top_frame = tk.Frame(self.root, bg="#f5f5f5")
        top_frame.pack(pady=(0,6))

        tk.Label(top_frame, text="Type a movie:", bg="#f5f5f5").pack(side=tk.LEFT, padx=(6,4))
        # Combobox for autocomplete-ish behavior
        self.combo_var = tk.StringVar()
        full_titles = list(self.movies['title'].values)
        self.combobox = ttk.Combobox(top_frame, textvariable=self.combo_var, values=full_titles, width=50)
        self.combobox.pack(side=tk.LEFT, padx=(0,8))
        self.combobox.bind("<KeyRelease>", self._on_keyrelease)

        btn = tk.Button(top_frame, text="Recommend", command=self.on_recommend_clicked, bg="#007acc", fg="white", width=12)
        btn.pack(side=tk.LEFT)

        # Results area (two columns: poster on left, details on right)
        result_frame = tk.Frame(self.root, bg="#f5f5f5")
        result_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        # Poster canvas (left)
        left_frame = tk.Frame(result_frame, bg="#ffffff", bd=1, relief=tk.SOLID)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0,8))
        self.poster_canvas = tk.Canvas(left_frame, width=300, height=450, bg="#ddd")
        self.poster_canvas.pack()

        # Right side: list of recommendations + description box
        right_frame = tk.Frame(result_frame, bg="#f5f5f5")
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.rec_listbox = tk.Listbox(right_frame, font=("Helvetica", 12), height=8)
        self.rec_listbox.pack(fill=tk.X, padx=4, pady=(0,6))
        self.rec_listbox.bind("<<ListboxSelect>>", self.on_rec_selected)

        # Overview text area
        self.overview_text = tk.Text(right_frame, wrap=tk.WORD, font=("Helvetica", 11), height=18)
        self.overview_text.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0,6))

        # Status bar
        self.status = tk.Label(self.root, text="", anchor=tk.W, bg="#f5f5f5")
        self.status.pack(fill=tk.X, side=tk.BOTTOM)

        # Keep reference for images to avoid garbage collection
        self._current_pil_image = None
        self._tk_image = None

    def _on_keyrelease(self, event):
        # basic filtering for combobox drop-down suggestions
        val = self.combo_var.get().lower()
        if val == "":
            self.combobox['values'] = list(self.movies['title'].values)
            return
        matches = [t for t in self.movies['title'].values if val in t.lower()]
        # limit size for responsiveness
        self.combobox['values'] = matches[:200]

    def on_recommend_clicked(self):
        movie_name = self.combo_var.get().strip()
        if movie_name == "":
            messagebox.showwarning("Input needed", "Please type a movie name")
            return
        recs = recommend_titles(self.movies, self.similarity, movie_name, top_k=7)
        if recs is None:
            messagebox.showerror("Not found", "Movie not found in database. Try selecting from the dropdown.")
            return

        # fill listbox and select first
        self.rec_listbox.delete(0, tk.END)
        for i, r in enumerate(recs):
            self.rec_listbox.insert(tk.END, f"{i+1}. {r['title']}")
        self.rec_list = recs
        self.rec_listbox.selection_clear(0, tk.END)
        self.rec_listbox.selection_set(0)
        self.rec_listbox.activate(0)
        # show first item's poster and overview
        self.show_item(0)

        self.status.config(text=f"Showing {len(recs)} recommendations for '{movie_name}'")

    def on_rec_selected(self, event):
        sel = event.widget.curselection()
        if not sel:
            return
        idx = sel[0]
        self.show_item(idx)

    def show_item(self, idx):
        item = self.rec_list[idx]
        # show overview
        overview = item.get('overview') or "No overview available."
        self.overview_text.delete(1.0, tk.END)
        self.overview_text.insert(tk.END, f"{item['title']}\n\n{overview}")

        # fetch and show poster
        poster_path = item.get('poster_path')
        pil_img = fetch_poster_image(poster_path)
        if pil_img is None:
            # show placeholder
            self.poster_canvas.delete("all")
            self.poster_canvas.create_text(150, 225, text="No poster available", font=("Helvetica", 12))
            return

        # resize maintaining aspect
        w, h = pil_img.size
        max_w, max_h = 300, 450
        scale = min(max_w / w, max_h / h)
        new_size = (int(w * scale), int(h * scale))
        pil_resized = pil_img.resize(new_size, Image.ANTIALIAS)

        # convert for tkinter
        self._tk_image = ImageTk.PhotoImage(pil_resized)
        self.poster_canvas.delete("all")
        self.poster_canvas.create_image(150, 225, image=self._tk_image)

# ---------- main ----------
def main():
    # check data files
    if not (os.path.exists(MOVIES_CSV) and os.path.exists(CREDITS_CSV)):
        message = (
            f"Cannot find dataset files.\n\n"
            f"Expected:\n  {MOVIES_CSV}\n  {CREDITS_CSV}\n\n"
            f"Make sure the MovieDataset folder is in the same directory as this script."
        )
        raise FileNotFoundError(message)

    movies, similarity = build_or_load_model()

    root = tk.Tk()
    app = MovieRecommenderApp(root, movies, similarity)
    root.mainloop()

if __name__ == "_main_":
    main()