# Assignment 20: Building and Deploying a Recommendation System

This project is a content-based movie recommender. It preprocesses genre and overview text, applies TF-IDF with unigrams and bigrams, computes cosine similarity, and serves recommendations through a Streamlit interface. `movies.csv` is the included small demonstration dataset.

## Run locally

```text
pip install -r requirements.txt
streamlit run app.py
```

To test recommendations for three items from the command line, run:

```text
python recommender.py
```

## GitHub repository

https://github.com/Sagarachary/A20-Recommendation-System

## Live application

https://a20-recommendation-system-udfn.onrender.com/

## Render deployment

The project is deployed as a Render Web Service on the free plan. Its configuration is:

- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

The deployed page was checked with three movie selections: The Last Garden, Midnight Detective, and Moonlight Melody.
