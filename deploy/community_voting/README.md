# Community voting API deployment

The API uses SQLAlchemy and supports SQLite for local development and PostgreSQL for a hosted service. Do not deploy the local SQLite file: Cloud Run instances are replaceable and their local filesystem is not durable. Use Cloud SQL for PostgreSQL in the same Google Cloud project linked to Firebase.

## Build and deploy

Set the placeholders for your Firebase-linked Google Cloud project and Cloud SQL instance. Enable Cloud Run, Cloud Build, Artifact Registry, and Cloud SQL Admin APIs; create a PostgreSQL Cloud SQL instance/database; and store the connection string as the Secret Manager secret `community-voting-database-url`.

The connection string must use SQLAlchemy's psycopg dialect and Cloud SQL Unix socket, for example:

```text
postgresql+psycopg://DB_USER:URL_ENCODED_PASSWORD@/DB_NAME?host=/cloudsql/PROJECT_ID:REGION:INSTANCE_NAME
```

Grant the Cloud Run runtime service account `roles/cloudsql.client` and `roles/secretmanager.secretAccessor`. Then build from the repository root:

```bash
gcloud artifacts repositories create community --repository-format=docker --location=REGION
gcloud builds submit --config deploy/community_voting/cloudbuild.yaml \
  --substitutions=_IMAGE=REGION-docker.pkg.dev/PROJECT_ID/community/community-voting:latest .
gcloud run deploy community-voting \
  --image REGION-docker.pkg.dev/PROJECT_ID/community/community-voting:latest \
  --region REGION \
  --allow-unauthenticated \
  --add-cloudsql-instances PROJECT_ID:REGION:INSTANCE_NAME \
  --set-secrets DATABASE_URL=community-voting-database-url:latest \
  --min 0 --max 3 --memory 512Mi --cpu 1 --concurrency 40
```

The API has its own bearer-token authentication; the unauthenticated Cloud Run ingress is needed so the Android client can reach it. Keep reviewer tokens private and provision only known users. The health check is `GET /healthz`; copy the HTTPS Cloud Run service URL into the app's Community server setting. Firebase Hosting is optional for the native Android app; if used as a proxy, configure a Hosting rewrite for `/sightings/**`, `/training/**`, and `/healthz` to this Cloud Run service.

## Create reviewer credentials

Provisioning is an operator action, not a public signup endpoint. Run the CLI with the same `DATABASE_URL` secret and issue each user a role-appropriate token through a private channel. Roles are `citizen`, `rescuer`, and `expert`; grant training curator access only to designated reviewers. Never place tokens in the app source or commit them.

```bash
python -m serpentguard.voting_api --db "$DATABASE_URL" add-user citizen
python -m serpentguard.voting_api --db "$DATABASE_URL" add-user expert --training-curator
```

## Notes before public rollout

- `create_all` provisions new tables at startup; this is a prototype schema bootstrap, not a versioned migration system. Back up the database before schema changes.
- Reviewer role verification and self-service account lifecycle are not implemented. The role assigned during operator provisioning controls vote weight.
- Evidence JPEGs (up to the API's configured per-image limit) are stored as PostgreSQL binary data. Set retention, backup, and storage limits before opening submissions broadly.
- Run the voting API tests with the repository's Python environment before deployment. For local use, SQLite remains supported with `python -m serpentguard.voting_api --db ./community.sqlite3 serve`.
