import pandas as pd
from flask import Flask, jsonify
from sklearn.neighbors import NearestNeighbors

app = Flask(__name__)

def recomendar(indexUsuario):
    movies_df = pd.read_csv(
        'https://raw.githubusercontent.com/krishnaik06/Recommendation_complete_tutorial/refs/heads/master/KNN%20Movie%20Recommendation/movies.csv',
        usecols=['movieId', 'title'],
        dtype={'movieId': 'int32', 'title': 'str'}
    )

    rating_df = pd.read_csv(
        'https://raw.githubusercontent.com/krishnaik06/Recommendation_complete_tutorial/refs/heads/master/KNN%20Movie%20Recommendation/ratings.csv',
        usecols=['userId', 'movieId', 'rating'],
        dtype={'userId': 'int32', 'movieId': 'int32', 'rating': 'float32'}
    )

    df = pd.merge(rating_df, movies_df, on='movieId')
    df_recommender = df.pivot_table(index='userId', columns='title', values='rating').fillna(0)

    if indexUsuario not in df_recommender.index:
        return {"erro": f"Usuário {indexUsuario} não encontrado"}

    modelo_knn = NearestNeighbors(metric='cosine', algorithm='brute')
    modelo_knn.fit(df_recommender)

    distancia, indices_vizinhos = modelo_knn.kneighbors(
        df_recommender.loc[indexUsuario].values.reshape(1, -1),
        n_neighbors=3
    )

    vizinho_proximo = df_recommender.index[indices_vizinhos.flatten()[1]]

    ds_usuario = df_recommender.loc[indexUsuario].to_frame(name='usuario')
    ds_vizinho = df_recommender.loc[vizinho_proximo].to_frame(name='vizinho')

    ds_titulos = pd.merge(ds_usuario, ds_vizinho, left_index=True, right_index=True)

    ds_titulos = ds_titulos[(ds_titulos['vizinho'] > 0) & (ds_titulos['usuario'] == 0)]
    ds_titulos = ds_titulos.sort_values(by='vizinho', ascending=False).head(5).reset_index()

    recomendacoes = [
        {
            "title": row['title'],
            "vizinho_rating": float(row['vizinho'])
        }
        for _, row in ds_titulos.iterrows()
    ]

    return {
        "usuario_base": int(indexUsuario),
        "vizinho_proximo": int(vizinho_proximo),
        "recomendacoes": recomendacoes
    }


@app.route('/recomendar/<index>')
def recommend_request(index):
    index = int(index)
    resultado = recomendar(index)
    return jsonify(resultado)


if __name__ == '__main__':
    app.run(debug=True)