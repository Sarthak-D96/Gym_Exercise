# Deploying GymRec (website + model) with Neon (database)

Two ways to host the same Docker image; the database is Neon either way:

* **[Google Cloud Run](#google-cloud-run)**: free monthly allowance, sleeps when unused. Use this
  if Hugging Face reports a CPU-basic quota limit for your account.
* **[Hugging Face Spaces](#hugging-face-spaces)**: free CPU tier, when your account gets it.

# Hugging Face Spaces

The website runs as one Docker container on a free Hugging Face **Docker Space**; the data
lives in **Neon** Postgres (already set up with `neon deploy`, see `.env`). The trained model
(`ml_models/gymrec_model_two_stage-20261125-1933/`) is part of the repository, so it ships with
the code.

```
browser (camera) ──HTTPS──► Space: gunicorn + Django + YOLO-pose + two-stage classifier
                                     │ pooled connection (DATABASE_URL)
                                     ▼
                               Neon Postgres (users, workouts, model registry)
```

## 0. Before the first deploy (on the laptop, both hosts)

The Neon database must have the tables and the model registered. Already done for the current
Neon branch; repeat after switching to a new Neon project or branch:

`deploy/neon_manage.sh` runs a `manage.py` command against Neon (`NEON_DATABASE_URL` in `.env`;
plain `python manage.py` and `runserver` use the local PostgreSQL):

```bash
deploy/neon_manage.sh migrate                                              # direct (unpooled) connection
deploy/neon_manage.sh install_model ml_models/gymrec_model_two_stage-20261125-1933
deploy/neon_manage.sh install_form_profiles ~/Downloads/form_profiles.json # optional, once you have it
```

## 1. Create the Space

huggingface.co → **New** → **Space**:
* Space name: e.g. `gymrec`
* SDK: **Docker** → *Blank*
* Hardware: **CPU basic** (free)
* Visibility: your choice (a private Space can only be opened by you while signed in)

## 2. Add the secrets

Space → **Settings** → **Variables and secrets** → **New secret** for each:

| Name | Value |
|---|---|
| `DATABASE_URL` | `NEON_DATABASE_URL` from `.env` (the `-pooler` one) |
| `DATABASE_URL_UNPOOLED` | `NEON_DATABASE_URL_UNPOOLED` from `.env` (used by `migrate` at start-up) |
| `DJANGO_SECRET_KEY` | a new random value: `python -c "import secrets; print(secrets.token_urlsafe(50))"` |
| `DJANGO_ALLOWED_HOSTS` | `.hf.space` |

Already set in the `Dockerfile` (override as variables if needed): `DJANGO_DEBUG=false`,
`RECOGNITION_ALLOW_SIMULATION=false`, `RECOGNITION_INPUT_SIZE=640`,
`DJANGO_CSRF_TRUSTED_ORIGINS=https://*.hf.space` (settings default).

## 3. Push the code

Hugging Face only accepts model files (`*.pt`, `*.joblib`) through Git LFS, while this repository
keeps them as plain git files. `deploy/push_to_space.sh` pushes a one-commit snapshot of your
current commit with the model files in LFS, replacing what the Space had. Your branches and
GitHub history are not changed.

One-time setup: install Git LFS (`brew install git-lfs`), create a **write** access token
(huggingface.co → Settings → Access Tokens), and add the Space as a remote:

```bash
git remote add space https://huggingface.co/spaces/<your-username>/gymrec
```

Then, for the first deploy and every update (commit first):

```bash
deploy/push_to_space.sh
```

When git asks for a password, paste the access token. The Space builds the image (about
10–15 minutes the first time: PyTorch, ultralytics) and starts it. Build and run logs are in the
Space's **Logs** tab. `DRY_RUN=1 deploy/push_to_space.sh` shows what would be pushed.

If the Space was created with another SDK (e.g. Static), the `sdk: docker` line at the top of
`README.md` switches it; if it doesn't, change it under the Space's **Settings**.

## 4. Open it

`https://<your-username>-gymrec.hf.space`, or the Space page's ⋮ menu → **Embed this Space**
→ *Direct URL*. Use that direct address for workouts: browsers only allow the camera on HTTPS,
and the direct page avoids iframe camera/cookie restrictions on the huggingface.co page.

The Neon database starts empty: sign up on the site. For demo data, run
`deploy/neon_manage.sh seed_demo` on the laptop.

## Things to know

* **Sleep:** a free Space sleeps when unused for a while; the next visit wakes it (a minute or two).
  Neon's compute also scales to zero and wakes on the first query (well under a second).
* **Speed:** CPU basic is slower than a laptop; the live page simply processes fewer frames per
  second. The rep counter is built for 3+ frames per second.
* **New model:** install it locally (`install_model`, which also registers it in Neon), add its
  folder to the `!ml_models/...` exceptions in `.gitignore` (and remove the old one), commit, then
  run `deploy/push_to_space.sh`.
* **Never** commit `.env`: the secrets above are the only place the database password belongs.

# Google Cloud Run

Cloud Build builds the `Dockerfile` in Google's network (only the source, about 30 MB, is uploaded;
`.gcloudignore` keeps `.env` and other secrets out), and Cloud Run runs it with HTTPS at
`https://gymrec-<id>.<region>.run.app`.

## One-time setup

1. **Google Cloud account and project:** console.cloud.google.com → create a project (e.g.
   `gymrec`) → **Billing**: link a billing account. Cloud Run needs one even when usage stays inside
   the free monthly allowance (new accounts also get trial credit).
2. **Google Cloud CLI** on the laptop, then sign in and select the project:
   ```bash
   brew install --cask google-cloud-sdk
   gcloud auth login
   gcloud config set project <your-project-id>
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
   ```
3. **Settings:** `deploy/cloudrun.env.yaml` holds the Neon URLs, a secret key and the allowed hosts
   (template: `deploy/cloudrun.env.example.yaml`). It is git-ignored and not uploaded with the source;
   `gcloud` sends its values to Cloud Run as environment variables.

## Deploy and update

```bash
deploy/deploy_cloud_run.sh
```

The first run asks to create an Artifact Registry repository (answer **Y**) and takes about
10–15 minutes; later deploys reuse cached layers. It prints the live URL at the end. Logs:
Cloud Run console → service `gymrec` → **Logs**.

Settings used: region `us-central1` (close to the Neon database in us-east-2), 2 vCPU / 2 GiB
(the models peak at about 0.6 GB), scale to zero when idle, a single instance (live workouts are kept in its memory), CPU boost at
start-up. Change them in `deploy/deploy_cloud_run.sh`.

## Costs and limits

* Request-based billing: you pay only while requests are processed, and the free allowance
  per billing account per month (180,000 vCPU-seconds, 360,000 GiB-seconds, 2 million requests at
  the time of writing) is about 25 hours of active processing with these settings. Every camera
  frame is one request. Check https://cloud.google.com/run/pricing and set a budget alert under
  **Billing → Budgets & alerts**.
* After an idle period the first visit starts an instance (about 10–20 s: loading PyTorch, YOLO
  and the models).

# AWS EC2 (one server, own database)

`deploy/ec2/docker-compose.yml` runs three containers on one instance:

```
browser ──HTTPS──► caddy (free Let's Encrypt certificate) ──► web (Django + models, Dockerfile) ──► db (Postgres)
```

The database runs on the same server (fast; no Neon round trips). Its data lives in a Docker
volume on the instance's disk.

## 1. Launch the instance (AWS console → EC2 → Launch instance)

* **Region:** Asia Pacific (Mumbai) `ap-south-1`, closest to India.
* **AMI:** Ubuntu Server 24.04 LTS (64-bit x86).
* **Type:** `c7i.large` (2 vCPU, 4 GB, compute-optimised; `c6i.large` or `c7a.large` if it isn't
  offered). Avoid `t2`/`t3` ("burstable") for live use: running the pose model several times a
  second uses up their CPU credits, then they slow down sharply (or bill extra in "unlimited"
  mode) and the camera view lags. The 1 GB free-tier types are too small for PyTorch + YOLO.
* **Key pair:** create one, download the `.pem` file.
* **Storage:** 20 GB gp3 (the image is about 2.6 GB, plus build space).
* **Security group:** allow SSH (22) from *My IP*, HTTP (80) and HTTPS (443) from anywhere.
* After launch: **Elastic IPs → Allocate → Associate** with the instance, so the address never changes.

## 2. A domain name pointing at the Elastic IP

HTTPS (needed for the camera) needs a domain. Free: https://www.duckdns.org → sign in → add a
subdomain (e.g. `gymrec`) → set its IP to the Elastic IP → you get `gymrec.duckdns.org`.
Or add an `A` record for a domain you own.

## 3. Set up the server

```bash
chmod 400 ~/Downloads/gymrec-key.pem
ssh -i ~/Downloads/gymrec-key.pem ubuntu@<elastic-ip>
git clone https://github.com/Sarthak-D96/Gym_Exercise.git
sh Gym_Exercise/deploy/ec2/setup.sh        # Docker, Compose, git, 4 GB swap
exit                                        # log in again so docker works without sudo
```

## 4. Configure and start

```bash
ssh -i ~/Downloads/gymrec-key.pem ubuntu@<elastic-ip>
cd ~/Gym_Exercise/deploy/ec2
cp .env.example .env && nano .env           # DOMAIN, secret key, database password, email
docker compose up -d --build                # first build: about 10-15 minutes
docker compose exec web python manage.py install_model ml_models/gymrec_model_two_stage-20261125-1933
docker compose exec web python manage.py createsuperuser
```

Open `https://<your-domain>`. Caddy gets the certificate on the first visit (a few seconds).

## 5. Check the speed (do this once)

```bash
docker compose exec web python manage.py benchmark_recognition
```

It times every step of a frame on this server (it picks the fastest PyTorch thread count itself)
and says whether the live page will keep up: under 150 ms per frame is full speed (about 6–7
frames/s). During a workout, the badge on the camera view shows the model time and the frame rate
your browser actually gets, network included (amber below 4 frames/s, red below 2.5).

What keeps it fast:

* the database is on the same server, and frames don't wait for it (live workouts are kept in
  memory and saved in the background, `workouts/live_state.py`);
* the models load and warm up when the server starts (`deploy/gunicorn.conf.py`), so the first
  frame isn't slow;
* a non-burstable CPU (above) and the Mumbai region (short round trips from India).

If it reports "too slow": check the instance type, then try `RECOGNITION_INPUT_SIZE=480` in
`deploy/ec2/.env` (smaller frames for the pose model, slightly less accurate) and
`docker compose up -d`.

## Day to day

* Logs: `docker compose logs -f web` (or `caddy`, `db`).
* Update after `git push` on the laptop: `cd ~/Gym_Exercise && git pull && cd deploy/ec2 && docker compose up -d --build`.
* Restart: `docker compose restart web`. Stop: `docker compose down` (data is kept in the volumes).
* Backup: `docker compose exec db pg_dump -U gymrec gymrec > backup.sql`.
* Costs: the instance bills per hour while running (a `.large` instance is roughly $2–3 a day;
  check AWS pricing for your region) plus the disk and the Elastic IP. **Stop** the instance when not demoing,
  and set a budget alert under Billing → Budgets.
