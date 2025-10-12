import pandas as pd
from flask import Flask
from sklearn.neighbors import NearestNeighbors

def recomendar(indexUsuario):
 movies_df= pd.read_csv('https://raw.githubusercontent.com/krishnaik06/Recommendation_complete_tutorial/refs/heads/master/KNN%20Movie%20Recommendation/movies.csv',
 usecols=['movieId', 'title'], dtype={'movieId':'int32','title': 'str'})

 rating_df = pd.read_csv('https://raw.githubusercontent.com/krishnaik06/Recommendation_complete_tutorial/refs/heads/master/KNN%20Movie%20Recommendation/ratings.csv',
 usecols=['userId', 'movieId','rating'], dtype={'userId':'int32','movieId': 'int32','rating': 'float32'})

 df = pd.merge(rating_df, movies_df, on='movieId')
 movie_features_df = df.pivot_table(index='userId', columns='title', values='rating').fillna(0)

 modelo_knn = NearestNeighbors(metric='cosine', algorithm='brute')
 modelo_knn.fit(movie_features_df)

 query_index = indexUsuario
 distances, indices = modelo_knn.kneighbors(movie_features_df.iloc[query_index, :].values.reshape(1, -1), n_neighbors=6)

 params = {}
 for i in range (0, len(distances.flatten())):
    if i !=0:
        params[str(movie_features_df.index[
         indices.flatten()[i]])] = str(distances.flatten()[1])
 return params


app = Flask(__name__)

@app.route('/recomendar/<index>')
def recommend_request(index):
    index = int(index)
    return recomendar(index)

if __name__ == '__main__':
    app.run()