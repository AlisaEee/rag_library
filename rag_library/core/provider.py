from abc import ABC, abstractmethod
from typing import List
class TextProcessor(ABC):
    @abstractmethod
    def process(self, text: str) -> str:
        pass

class Chunker(ABC):
  """Абстрактный класс для стратегий чанкирования"""
  @abstractmethod
  def chunk(self, text: str) -> List[str]:
      pass

class Strategy(ABC):
  """Абстрактный класс стратегии извлеченения"""
  @abstractmethod
  def index_documents(self, documents: List[str]) -> None:
    pass

  @abstractmethod
  def run(self, state: dict) -> dict:
    pass

  @abstractmethod
  def run_batch(self, states: List[dict]) -> List[dict]:
    pass