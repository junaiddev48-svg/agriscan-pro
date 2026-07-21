# Deploying Agri Scan Pro (Render / Railway)

## 0. Rotate exposed credentials first (important!)

The MongoDB password and Gmail app password were previously hardcoded in `app.py`.
Treat them as compromised:

1. **MongoDB Atlas** → Database Access → edit `agriscan_user` → set a new password. Update `MONGO_URI` everywhere.
2. **Gmail** → Google Account → Security → App passwords → delete the old one, create a new one. Update `EMAIL_PASSWORD`.

## 1. What the app needs to run

Files: `app.py`, `model.tflite`, `class_names.txt`, `templates/`, `static/`, `requirements.txt`, `Procfile`.
The heavy `.h5` models, `dataset/`, and `venv/` are NOT needed in production (excluded via `.gitignore`).

Environment variables (see `.env.example`):

| Variable | Required | Purpose |
|---|---|---|
| `SECRET_KEY` | yes | Session + password-reset token signing |
| `MONGO_URI` | yes | MongoDB Atlas connection string |
| `EMAIL_USER` / `EMAIL_PASSWORD` | no | Gmail sending (emails skipped if unset) |
| `BASE_URL` | no | Public URL used in reset emails |

## 2. Push to GitHub

```bash
git init
git add .
git commit -m "Deployment-ready Agri Scan Pro"
git remote add origin https://github.com/YOUR_USERNAME/agriscan-pro.git
git push -u origin main
```

`.gitignore` already excludes `.env`, `venv/`, `dataset/`, and the `.h5` models. Verify with `git status` that `.env` is not listed.

## 3. Deploy on Render

1. render.com → New → Web Service → connect the GitHub repo.
2. Render reads `render.yaml` automatically (Python 3.11, gunicorn start command, `/health` health check).
3. In the dashboard, set the env vars marked `sync: false`: `MONGO_URI`, `EMAIL_USER`, `EMAIL_PASSWORD`, and later `BASE_URL` (your `https://….onrender.com` URL).
4. Deploy. First build takes a few minutes.

### MongoDB Atlas network access
Atlas → Network Access → allow `0.0.0.0/0` (or Render's static IPs on paid plans), otherwise the app can't reach the database.

### Railway instead of Render
Same repo works: Railway detects the `Procfile`. Set the same environment variables in the Railway dashboard and set `PYTHON_VERSION=3.11` if needed.

## 4. Verify after deploy

- `https://yourapp.onrender.com/health` → `{"status": "ok", "classes": 38}`
- Sign up, log in, upload a leaf photo, check detection history.
- Trigger a password reset and confirm the emailed link uses your public URL.

## Notes / limits

- **Free tier sleep:** Render free services sleep after 15 min idle; first request after that takes ~30-60s.
- **Memory:** the app uses the 3.2 MB `model.tflite` (not full TensorFlow), so it fits the 512 MB free tier.
- **Uploads:** images are processed in memory and results stored in MongoDB; nothing is written to local disk (good, since free-tier disks are ephemeral).
