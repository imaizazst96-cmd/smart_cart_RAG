# SmartCart Pakistan — RAG customer support

A Streamlit demonstration of native FAISS retrieval and Groq generation.
The products and business documents are fictional.

## Architecture

Question -> MiniLM embedding -> FAISS IndexFlatIP -> top chunks from JSON ->
context + instructions -> Groq -> response and retrieved evidence.

The offline indexing notebook in Google Colab is separate from the deployed
application. The app never regenerates document embeddings.

## Repository layout

```
SmartCart_RAG/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
├── data/
│   └── vector_store/
│       ├── README.md
│       ├── index.faiss     # add your Colab file
│       └── chunks.json     # add your Colab file
├── rag/
│   ├── __init__.py
│   ├── config.py
│   ├── retrieval.py
│   ├── prompts.py
│   ├── generation.py
│   └── pipeline.py
└── tests/
    └── test_rag.py
```

## 1. Add your data

Download index.faiss and chunks.json from Google Drive's SmartCart_RAG/
vector_store/ folder. Put them in this project's data/vector_store/ folder.
They must be the matching files from the same Colab indexing run, with
normalized 384-dimensional MiniLM embeddings in an IndexFlatIP index.
Do not reorder the JSON list. No original PDFs or indexing dependencies
are needed by the app. Keep raw documents and the notebook in Drive.
Never load a FAISS binary from an untrusted source.

## 2. Run locally (optional)

Use Python 3.12. In Windows PowerShell, from the extracted project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Edit .streamlit/secrets.toml and replace the placeholder with your Groq key.
Then:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Alternative on Linux/macOS: create a venv with python3.12 -m venv .venv,
use .venv/bin/python -m pip install -r requirements.txt and
.venv/bin/python -m streamlit run app.py.

The model is downloaded on first startup. This deployment uses CPU PyTorch.
The first installation can take time. Do not commit your actual secrets file.

## 3. Upload to GitHub

Create a new repository (e.g. smartcart-rag). Upload all project files and
folders, including hidden .streamlit and .gitignore files, with app.py and
requirements.txt at the repository root. Include the two Colab artifacts.
Git CLI is optional:

```bash
git init
git add .
git commit -m "Add SmartCart RAG application"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/smartcart-rag.git
git push -u origin main
```

If a remote already has commits, clone it and copy the project contents instead.
Review staged files with git status before committing. Never upload real API keys.
Public repositories expose chunks.json and other committed data, so use a private
repo for sensitive business data. This dataset is synthetic.

## 4. Deploy to Streamlit Community Cloud

1. Go to https://share.streamlit.io/ and sign in with GitHub.
2. Create app and select your existing repository.
3. Branch: main. Main file path: app.py.
4. Advanced settings: choose Python 3.12.
5. Add the secrets below using your own key and a Groq model available in your account.

```toml
GROQ_API_KEY = "YOUR_REAL_KEY"
GROQ_MODEL = "openai/gpt-oss-120b"
```

6. Save and deploy. Check the build and app logs if startup fails.

This is a teaching prototype. Chat messages are displayed within a session,
but questions are retrieved independently; use self-contained questions.
Source labels refer to retrieved passages; relevance scores are not factual
confidence. Prompts reduce hallucinations but do not eliminate them.
The app has no authentication, abuse prevention, live stock or order APIs.
A publicly accessible app can consume your Groq quota; restrict access or
enable appropriate project limits before sharing widely. Do not submit
personal information or secrets as questions.

## 5. Smoke tests

- Ask for the SmartBeat X1 price (PKR 4,500).
- Ask whether the Vision 24 monitor qualifies for COD (no).
- Ask about express delivery to Mingora (unavailable).
- Ask about iPhones (not covered by the knowledge base).
- Check the answer's referenced source numbers against the expandable evidence.

Run offline unit tests with:
```bash
python -m unittest discover -s tests -v
```

When updating policy documents, rerun the Colab indexing notebook, then replace
both index.faiss and chunks.json together in a single Git commit.

## Troubleshooting

- Missing files: confirm data/vector_store/ exists with both exact filenames.
- Artifact mismatch: copy both files from the same Colab run.
- API error: verify the Groq key, model access and account limits.
- Startup delay: first model download and dependency install take time.
- Resource errors: Community Cloud has variable CPU/memory limits; review logs.
- Dependency error: confirm Python 3.12. CPU wheel availability depends on platform.

Deployment docs:
https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management
