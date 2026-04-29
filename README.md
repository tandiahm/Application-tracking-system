# ResAI (Campus Edition)

This project is split into two deployable services:

- `backend/` FastAPI service (AI + PDF + job-search logic)
- `frontend/` Streamlit UI (student-facing web app)

## Local dev (quick start)
1. Start backend:
```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000
```
2. Start frontend in another terminal:
```bash
cd frontend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export BACKEND_URL=http://localhost:8000
streamlit run app.py
```

## Publish as two public GitHub repos
Use this plan:
- Repo 1: `resai-backend`
- Repo 2: `resai-frontend`

See commands below (run from this project root):

```bash
# Create backend repo directory
mkdir -p ../resai-backend
rsync -av --exclude '.venv' --exclude '__pycache__' --exclude '.DS_Store' backend/ ../resai-backend/
cd ../resai-backend
git init
git add .
git commit -m "Initial backend"
# gh repo create <YOUR_GITHUB_USERNAME>/resai-backend --public --source=. --remote=origin --push

# Create frontend repo directory
mkdir -p ../resai-frontend
rsync -av --exclude '.venv' --exclude '__pycache__' --exclude '.DS_Store' frontend/ ../resai-frontend/
cd ../resai-frontend
git init
git add .
git commit -m "Initial frontend"
# gh repo create <YOUR_GITHUB_USERNAME>/resai-frontend --public --source=. --remote=origin --push
```

Uncomment and run the `gh repo create ...` commands once you are logged in to GitHub CLI (`gh auth login`).
