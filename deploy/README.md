# Deploying

One Linux server runs three containers: Caddy (HTTP/HTTPS) → the FastAPI app (API + web page) →
Postgres with pgvector. The database is restored from a dump, so no re-indexing is needed.

## Requirements

- A Linux server with **2 GB RAM** (measured idle use: app 720 MB, Postgres 53 MB, Caddy 25 MB;
  1 GB is too tight) and about 10 GB disk. The app image is 2.15 GB.
  ARM (for example AWS Graviton) or x86 both work; the image builds for the server's architecture.
- Ports 80 and 443 open to the internet; port 22 for SSH, ideally from your IP only.
- Docker with the compose plugin.
- An OpenAI API key. **Set a monthly spending limit on it in the OpenAI dashboard** before you
  make the URL public; the app's daily budget is a second line of defense, not the only one.

## Steps

1. On your laptop, export the index (the database must be running):
   ```bash
   scripts/export_db.sh                     # writes data/db.dump (about 210 MB)
   ```
2. Copy the project to the server (the dump is not in git):
   ```bash
   rsync -av --exclude .venv --exclude web/node_modules --exclude data/pdfs --exclude runs \
     ./ user@SERVER:financebench-qa/
   ```
3. On the server:
   ```bash
   cd financebench-qa
   cp deploy/env.example .env && nano .env   # OPENAI_API_KEY, POSTGRES_PASSWORD, ACCESS_CODE, ...
   docker compose -f docker-compose.prod.yml up -d --build
   docker compose -f docker-compose.prod.yml logs -f app     # wait for "Application startup complete"
   ```
   The first start restores the database (a few minutes); the app waits until it is ready.
4. Open `http://SERVER_IP/`. For HTTPS, point a domain's DNS A record at the server, set
   `DOMAIN=your.domain` in `.env`, and run `docker compose -f docker-compose.prod.yml up -d` again.

## Guardrails (in `.env`)

| Variable | Default | Effect |
|---|---|---|
| `ACCESS_CODE` | empty | If set, the page asks for this code before answering. Recommended for a public URL. |
| `DAILY_BUDGET_USD` | 2.00 | Answers stop for the rest of the UTC day once the estimated spend reaches this. |
| `RATE_LIMIT_PER_HOUR` | 20 | Questions per visitor (IP) per hour. |
| `LOG_QUESTIONS` | 0 | Question text is not logged unless set to 1. |

Limits are kept in memory: correct for one server. A restart resets the day's spend counter, which
is one more reason to set the provider-side spending limit.

## Updating

```bash
git pull && docker compose -f docker-compose.prod.yml up -d --build app
```
