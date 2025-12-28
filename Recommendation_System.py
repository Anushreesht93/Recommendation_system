import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample movie dataset
data = {
    'title': ['Avatar', 'Titanic', 'Avengers', 'Iron Man', 'Interstellar'],
    'genre': [
        'sci-fi action adventure',
        'romance drama',
        'action superhero',
        'action sci-fi',
        'sci-fi space drama'
    ]
}

df = pd.DataFrame(data)

# Convert text data to vectors
vectorizer = CountVectorizer()
genre_matrix = vectorizer.fit_transform(df['genre'])

# Compute similarity
similarity = cosine_similarity(genre_matrix)

def recommend(movie_name):
    index = df[df['title'] == movie_name].index[0]
    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print(f"Movies similar to '{movie_name}':")
    for i in scores[1:4]:
        print(df.iloc[i[0]]['title'])

# Test
recommend("Avatar")