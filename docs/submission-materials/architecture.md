# ארכיטקטורת המערכת

ראו `architecture.svg` (ו־`/about` באתר).

- **Frontend (Next.js, פורט 3000)** — שבעה מסכים בעברית RTL; לקוח API מרכזי (`frontend/lib/api.ts`), כתובת ב־`NEXT_PUBLIC_API_BASE_URL`.
- **FastAPI (פורט 8765)** — נקודות קצה `/api/...`; אימות Pydantic קפדני; CORS מוגבל; המודלים נטענים פעם אחת בעלייה, **אחרי אימות גיבוב ההקפאה**; אין אימון, אין שימוש בנתוני Test, אין שמירה או רישום של קלט.
- **ML Models** — חמש הגישות (קבצי `joblib` לקריאה בלבד).
- **שכבת המחקר (Offline)** — Dataset → Training Pipeline (מחברות `notebooks/`, קוד ב־`ml/`) → Saved Models (`models/`) → Research Results (`results/`).
