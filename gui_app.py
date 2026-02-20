import tkinter as tk
from tkinter import messagebox
import pandas as pd
import pickle

# Load saved data
movies = pd.read_pickle("movie_list.pkl")
similarity = pickle.load(open("similarity.pkl", "rb"))

def recommend(movie):
    movie = movie.lower()
    
    if movie not in movies['title'].str.lower().values:
        return None
    
    index = movies[movies['title'].str.lower() == movie].index[0]
    distances = similarity[index]
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

    recommended = []
    for i in movies_list:
        recommended.append(movies.iloc[i[0]].title)
    return recommended

# GUI window
root = tk.Tk()
root.title("Movie Recommendation System")
root.geometry("500x400")
root.config(bg="#242424")

# Heading
title_label = tk.Label(
    root, 
    text="Movie Recommendation System",
    fg="white", 
    bg="#242424",
    font=("Arial", 16, "bold")
)
title_label.pack(pady=20)

# Input box
entry = tk.Entry(root, font=("Arial", 14), width=30)
entry.pack(pady=10)

# Function for button click
def on_recommend():
    movie_name = entry.get().strip()
    
    if movie_name == "":
        messagebox.showwarning("Input Error", "Please enter a movie name.")
        return
    
    result = recommend(movie_name)
    
    if result is None:
        messagebox.showerror("Not Found", "Movie not found in database.")
        return

    # Clear old results
    result_box.delete(0, tk.END)

    # Insert new results
    for m in result:
        result_box.insert(tk.END, "• " + m)

# Button
btn = tk.Button(
    root, 
    text="Recommend", 
    command=on_recommend,
    font=("Arial", 12, "bold"),
    bg="#00aaff",
    fg="white",
    width=15
)
btn.pack(pady=10)

# Results listbox
result_box = tk.Listbox(root, width=40, height=10, font=("Arial", 12))
result_box.pack(pady=20)

# Start application
root.mainloop()