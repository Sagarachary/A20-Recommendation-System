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

## GitHub setup

Create an empty GitHub repository, then run these commands from this project folder (replace the URL with your repository URL):

```text
git init
git add app.py recommender.py movies.csv requirements.txt README.md .gitignore
git commit -m "Build content-based movie recommender"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

## Render deployment

Create a Render Web Service connected to the GitHub repository. Use:

- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

After deployment, open the Render URL and test recommendations for at least three different movies. Add the real deployed URL to your submission after Render creates it. The repository and live service must be created from your own GitHub and Render accounts.
