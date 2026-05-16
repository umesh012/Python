from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent import TaskStore, run_agent, build_prompt
from config import settings

app = FastAPI(
    title="Enterprise Agentic AI",
    description="A LangGraph-enabled Python AI agent service for enterprise workflows.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

task_store = TaskStore()


class AgentRequest(BaseModel):
    objective: str
    context: str | None = None


class AgentTaskResponse(BaseModel):
    id: str
    objective: str
    context: str | None
    prompt: str
    status: str
    output: str | None = None


class AgentExecuteResponse(BaseModel):
    id: str
    output: str
    status: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "app": "enterprise-agentic-ai"}


@app.post("/api/agent/execute", response_model=AgentExecuteResponse)
def execute_agent(request: AgentRequest):
    prompt = build_prompt(request.objective, request.context)
    task = task_store.create_task(request.objective, request.context, prompt)

    try:
        output = run_agent(request.objective, request.context)
        task_store.update_task(task.id, status="completed", output=output)
        return AgentExecuteResponse(id=task.id, output=output, status="completed")
    except Exception as exc:
        task_store.update_task(task.id, status="failed", output=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/agent/tasks", response_model=list[AgentTaskResponse])
def list_tasks():
    return [AgentTaskResponse(**task.model_dump()) for task in task_store.list_tasks()]


@app.get("/api/agent/tasks/{task_id}", response_model=AgentTaskResponse)
def get_task(task_id: str):
    task = task_store.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return AgentTaskResponse(**task.model_dump())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host=settings.app_host, port=settings.app_port, log_level=settings.log_level)
