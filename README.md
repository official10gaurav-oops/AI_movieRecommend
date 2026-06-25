# CineAI — AI Movie Recommendation System

Minimal instructions to run and deploy the Streamlit app.

## Local setup

1. Create and activate a Python virtual environment (optional but recommended):

```bash
python -m venv venv
# Windows
venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run streamlit_app.py
```

## Deploy (Render / Heroku compatible)

- Ensure `requirements.txt` and `Procfile` are present (they are included).
- Push the repository to GitHub and connect your service (Render/Heroku) to the repo.
- The `Procfile` uses the `$PORT` environment variable for hosting platforms.

## Notes

- Some dependencies (e.g. `scikit-surprise`) may require build tools on the host. If deployment fails during build, consider pretraining the collaborative model locally and loading a pickled model instead.
