import json
import openai
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4
from datetime import datetime

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from config import settings


class OpenAIChatModel(SimpleChatModel):
    model_name: str = Field(default_factory=lambda: settings.openai_model_name)
    temperature: float = Field(default_factory=lambda: settings.openai_temperature)
    max_tokens: int = Field(default_factory=lambda: settings.openai_max_tokens)
    api_key: str = Field(default_factory=lambda: settings.openai_api_key)
    api_base: str | None = Field(default_factory=lambda: settings.openai_api_base)

    @property
    def _llm_type(self) -> str:
        return "openai"

    def _ensure_openai_config(self) -> None:
        if self.api_key:
            openai.api_key = self.api_key
        if self.api_base:
            openai.api_base = self.api_base

    def _message_to_openai(self, message: BaseMessage) -> dict[str, Any]:
        role = getattr(message, "type", None)
        if role is None:
            role = message.__class__.__name__.replace("Message", "").lower()

        role_map = {
            "human": "user",
            "ai": "assistant",
            "assistant": "assistant",
            "system": "system",
            "tool": "tool",
            "function": "tool",
        }
        role = role_map.get(role, role)
        content = getattr(message, "content", "")
        if isinstance(content, list):
            content = "\n".join(str(item) for item in content)
        return {"role": role, "content": str(content)}

    def _call(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> str:
        self._ensure_openai_config()
        payload_messages = [self._message_to_openai(message) for message in messages]

        response = openai.ChatCompletion.create(
            model=self.model_name,
            messages=payload_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stop=stop,
            **kwargs,
        )

        choice = response.choices[0]
        message = choice.message if hasattr(choice, "message") else choice["message"]
        content = message.get("content", "")
        return str(content).strip()

    async def _agenerate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> str:
        return self._call(messages, stop=stop, run_manager=run_manager, **kwargs)


DEFAULT_DATA_PATH = Path(__file__).parent / "data"
DEFAULT_DATA_PATH.mkdir(parents=True, exist_ok=True)
TASK_STORE_PATH = DEFAULT_DATA_PATH / "task_store.json"


class AgentTask(BaseModel):
    id: str
    objective: str
    context: str | None = None
    prompt: str
    status: str = "pending"
    output: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    logs: list[str] = Field(default_factory=list)


class TaskStore:
    def __init__(self, path: Path = TASK_STORE_PATH):
        self.path = path
        self._tasks: dict[str, AgentTask] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text())
                for item in data:
                    task = AgentTask(**item)
                    self._tasks[task.id] = task
            except Exception:
                self._tasks = {}

    def _persist(self) -> None:
        self.path.write_text(json.dumps([task.model_dump() for task in self._tasks.values()], default=str, indent=2))

    def create_task(self, objective: str, context: str | None, prompt: str) -> AgentTask:
        task = AgentTask(id=str(uuid4()), objective=objective, context=context, prompt=prompt)
        self._tasks[task.id] = task
        self._persist()
        return task

    def update_task(self, task_id: str, **fields: Any) -> AgentTask:
        task = self._tasks[task_id]
        for key, value in fields.items():
            setattr(task, key, value)
        task.updated_at = datetime.utcnow()
        self._persist()
        return task

    def list_tasks(self) -> list[AgentTask]:
        return list(self._tasks.values())

    def get_task(self, task_id: str) -> AgentTask | None:
        return self._tasks.get(task_id)


@lru_cache()
def get_agent() -> Any:
    model = OpenAIChatModel()
    return create_agent(model=model, system_prompt=settings.agent_system_prompt)


def extract_agent_response(output: dict[str, Any]) -> str:
    messages = output.get("messages", [])
    if not isinstance(messages, list):
        return str(output)

    for message in reversed(messages):
        role = getattr(message, "type", None) or getattr(message, "role", None)
        if role in {"ai", "assistant"}:
            return getattr(message, "content", str(message))
        if isinstance(message, dict) and message.get("type") in {"ai", "assistant"}:
            return message.get("content", "")

    return str(output)


def build_prompt(objective: str, context: str | None = None) -> str:
    if context:
        return f"Context:\n{context.strip()}\n\nObjective:\n{objective.strip()}"
    return objective.strip()


def run_agent(objective: str, context: str | None = None) -> str:
    agent = get_agent()
    prompt = build_prompt(objective, context)
    state = {"messages": [HumanMessage(content=prompt)]}
    result = agent.invoke(state)
    return extract_agent_response(result)
