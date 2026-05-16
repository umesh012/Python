# Enterprise Agentic AI

A Python enterprise-grade AI service built with LangGraph and FastAPI.

## What this project includes

- `app.py` — FastAPI service exposing enterprise agent endpoints
- `agent.py` — OpenAI-backed chat model and LangChain/LangGraph agent orchestration
- `config.py` — environment-based configuration using Pydantic
- `Dockerfile` — container definition for production deployment
- `requirements.txt` — pinned dependency list for a reproducible environment
- `data/task_store.json` — runtime task history storage (created automatically)

## Getting started

1. Create and activate your virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set your OpenAI API key:
   ```bash
   export OPENAI_API_KEY="your-api-key"
   ```
4. Run the server:
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```

## API Endpoints

- `GET /health` — service health check
- `POST /api/agent/execute` — run an enterprise objective
- `GET /api/agent/tasks` — list saved agent requests
- `GET /api/agent/tasks/{task_id}` — inspect a saved request

### Example request

```bash
curl -X POST http://localhost:8000/api/agent/execute \
  -H "Content-Type: application/json" \
  -d '{"objective":"Create a launch-ready product roadmap","context":"We are launching a B2B SaaS product in Q3."}'
```

## Deployment recommendations

For enterprise readiness, deploy this containerized service behind a managed platform with secure secret storage and autoscaling.

### Best option

- **Google Cloud Run** or **AWS Fargate** — fully managed container platforms with built-in autoscaling, secrets, and HTTP load balancing.

### Other strong options

- **AWS ECS / EKS** — for tight AWS integration and support for multi-container microservices
- **Azure Container Apps** — if your organization is on Azure and needs simple container deployment
- **DigitalOcean App Platform** — if you prefer a lightweight managed container environment

### Enterprise deployment notes

- Store `OPENAI_API_KEY` in **Secrets Manager** / **Key Vault** / **Secret Manager**
- Use **HTTPS** and a private VPC if the app calls internal services
- Add logging, monitoring, and request tracing for production observability
- Scale with a container orchestrator or serverless container service

## Notes

- This project uses LangGraph via LangChain agent orchestration for structured agent execution.
- The service is designed as a foundation for enterprise workflows and can be extended with tool integrations, database persistence, and multi-tenant support.
