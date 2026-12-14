# ShopEase AI Support Chatbot

An NLP chatbot for customer support / FAQs, built with Python, NLTK, Transformers, Flask and SQLite.

## Features

- NLTK preprocessing (tokenize, lowercase, stop-word removal, lemmatization)
- Semantic intent matching with a Transformers sentence-embedding model (`all-MiniLM-L6-v2`)
- Automatic keyword-matching fallback if the transformer model can't be loaded
- Contextual follow-ups (ask about a refund, then "how long does that take?")
- Low-confidence fallback replies
- Every interaction logged to SQLite (time, session, message, reply, intent, confidence)
- Admin dashboard at `/admin` with stats, logs and CSV export

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

The first run downloads the NLTK data and the transformer model (about 90 MB), so it needs internet and may take a minute.

## Admin page

http://127.0.0.1:5000/admin - default login `admin` / `admin123`.
Change it with environment variables before deploying:

```bash
set ADMIN_USER=myadmin
set ADMIN_PASSWORD=a-strong-password
set SECRET_KEY=some-long-random-string
```

(Use `export` instead of `set` on macOS / Linux.)

## Project structure

```
chatbot/
├── app.py            Flask routes (chat, reset, admin, CSV export)
├── nlp_engine.py     Preprocessing + intent matching + context
├── database.py       SQLite logging helpers
├── intents.json      FAQ dataset (21 intents) - edit this to change the topic
├── templates/        index.html (chat UI), admin.html (logs)
├── static/           style.css, script.js
├── requirements.txt
├── Procfile          for Render / Heroku-style hosting
└── .gitignore
```

## Customizing

1. Open `intents.json` and edit patterns/responses (e.g. turn it into a college helpdesk).
2. Add a new intent by copying an existing block and giving it a unique `tag`.
3. For a follow-up intent, add `"context_filter": ["tag_of_previous_intent"]`.
4. Tune `self.threshold` in `nlp_engine.py` if the bot answers too eagerly or too rarely.

## Deployment

- **PythonAnywhere** (free): upload the folder, create a virtualenv, `pip install -r requirements.txt`, point the WSGI file at `app`.
- **Render** (free tier): connect your GitHub repo, build command `pip install -r requirements.txt`, start command `gunicorn app:app`.

Free tiers have little RAM, and the transformer model may not fit. Set the environment variable
`USE_TRANSFORMER=0` to run in keyword mode (lighter), or remove `sentence-transformers` from
`requirements.txt` for a much smaller install. The bot works either way.

## Testing ideas for your report

| User says | Expected intent |
|-----------|-----------------|
| "Where is my package?" | order_status |
| "I want my money back" | refund_policy |
| (then) "how long does that take?" | refund_timeline (context) |
| "do you take UPI?" | payment_methods |
| "blah blah" | fallback |
