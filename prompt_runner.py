from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Literal, Optional, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_fixed
from tqdm import tqdm


ResponseType = TypeVar('ResponseType', bound=BaseModel)


@dataclass
class PromptPair:
    system: str
    user: str

    def to_list(self) -> list[dict]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]


class BasePromptConfig(ABC):

    @abstractmethod
    def format(self, *args, **kwargs) -> PromptPair:
        pass


@dataclass
class PromptRunnerConfig:
    model: str = "gpt-4.1"
    gpt_reasoning_model: bool = False
    gpt_reasoning_effort: Optional[Literal["minimal", "low", "medium", "high"]] = None
    temperature: float = 0.1
    max_new_tokens: int = 1024
    top_p: float = 0.95


class PromptRunner:

    def __init__(self, config: PromptRunnerConfig,
                 openai_client: OpenAI,
                 num_threads: int = 10) -> None:
        self.config = config
        self.openai_client = openai_client
        self.num_threads = num_threads

    @retry(stop=stop_after_attempt(5), wait=wait_fixed(60))
    def _run_single(self, prompt_pair: PromptPair, response_type: Type[ResponseType]) -> ResponseType:
        try:
            kwargs = dict(
                temperature=self.config.temperature,
            )
            if self.config.gpt_reasoning_model:
                kwargs['max_completion_tokens'] = self.config.max_new_tokens
                if self.config.gpt_reasoning_effort is not None:
                    kwargs['reasoning_effort'] = self.config.gpt_reasoning_effort
            else:
                kwargs['max_tokens'] = self.config.max_new_tokens
            
            response = self.openai_client.beta.chat.completions.parse(
                model=self.config.model,
                messages=prompt_pair.to_list(),
                response_format=response_type,
                **kwargs
            )
            return response.choices[0].message.parsed

        except Exception as e:
            print(f"Error during running the prompt: {e}")
            return None

    def run(self, prompt_pairs: list[PromptPair],
            response_type: Type[ResponseType],
            show_progress: bool = True) -> list[ResponseType]:
        partial_function = partial(self._run_single, response_type=response_type)
        with ThreadPoolExecutor(max_workers=self.num_threads) as executor:
            return list(tqdm(
                executor.map(partial_function, prompt_pairs),
                total=len(prompt_pairs),
                desc="Running PromptRunner",
                disable=not show_progress,
            ))
