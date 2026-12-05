# Cloud Run Deployment Rules
- Bind the HTTP server to 0.0.0.0 and read PORT from environment variables (default 8080).
- Keep the app stateless; do not rely on local container disk across restarts.
- Include a /healthz route returning HTTP 200.
- Use the official google-genai SDK (>=3.5.0) with client.interactions.create and read GEMINI_API_KEY from environment variables; never hardcode keys.
- Never commit .env or API keys to git.
- Include a clean Dockerfile (with ffmpeg) and requirements.txt.
