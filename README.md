# AuroraStay policy assistant

An internal proof of concept that retrieves hotel policy information and generates an answer with PDF source names.

## Prerequisites

- Docker with sufficient disk space to install CPU PyTorch and the embedding model.
- Network access to Python package indexes and Hugging Face during the backend build.
- An OpenAI-compatible API key and base URL, available as `OPENAI_API_KEY` and `OPENAI_API_BASE` environment variables. Never commit these values.

## Build

From the repository root:

```bash
docker build -t aurora-backend ./backend
docker build -t aurora-frontend ./frontend
```

If container downloads time out even though the host can reach the package sites, a smaller MTU worked in one GitHub Codespace. Test this workaround in the affected environment:

```bash
docker network create --driver bridge --opt com.docker.network.driver.mtu=1400 aurora-net
DOCKER_BUILDKIT=0 docker build --network aurora-net -t aurora-backend ./backend
DOCKER_BUILDKIT=0 docker build --network aurora-net -t aurora-frontend ./frontend
```

This network setting is environment-specific and may not solve every network timeout. The legacy builder may be unavailable in some Docker installations.

## Run

Create a shared Docker network if you have not already created `aurora-net`:

```bash
docker network create aurora-net
```

Set the two API environment variables in your shell or Codespaces secrets without printing them. Then run:

```bash
docker run -d --name aurora-backend --network aurora-net -p 7860:7860 -e OPENAI_API_KEY -e OPENAI_API_BASE aurora-backend
docker run -d --name aurora-frontend --network aurora-net -p 8501:8501 -e BACKEND_URL=http://aurora-backend:7860 aurora-frontend
```

Open port 8501 in a browser. In Codespaces, configure the forwarded ports and visibility appropriate for your users. The backend must be reachable from the frontend container.

