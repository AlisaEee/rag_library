from dataclasses import dataclass,field
from typing import List, Optional
from rag_library.core.states import RagState
from rag_library.core.stages import Stage, ChunkingStage, PreprocessingStage, RetrievalStage
from rag_library.logger import logger

@dataclass
class RagPipeline():
  """Основной класс, реализующий конвейер RAG"""
  stages: List[Stage]
  documents: List[str]
  name: str = "Pipeline"
  topk: int = 3
  _processed_docs: Optional[List[str]] = field(default=None, init=False, repr=False)

  def __post_init__(self) -> None:
    self._validate_stages_order()
    self.index_documents()
    logger.info(f"Конвейер RAG {self.name} создан")
    logger.info(f"- Стадии: {[s.__class__.__name__ for s in self.stages]}")
    logger.info(f"- Кол-во документов: {len(self.documents)}")
    logger.info(f"- Top-K: {self.topk}")


  def get_stages(self) -> List[Stage]:
    return self.stages

  def get_name(self) -> str:
    return self.name

  def _validate_stages_order(self):
    stage_order = {
        'ChunkingStage': 0,
        'PreprocessingStage': 1,
        'RetrievalStage': 2,
        'GenerationStage': 3,
    }

    last_order = -1
    for i, stage in enumerate(self.stages):
        stage_name = stage.__class__.__name__
        current_order = stage_order.get(stage_name, 999)
        if current_order < last_order:
          if not (stage_name == 'PreprocessingStage' and self.stages[i-1].__class__.__name__ == 'ChunkingStage'):
            if not (stage_name == 'ChunkingStage' and self.stages[i-1].__class__.__name__ == 'PreprocessingStage'):
              raise ValueError(
                  f"Неверная позиция стадии {i}: {stage_name} "
                  f"не может быть после {self.stages[i-1].__class__.__name__}."
              )
        last_order = current_order
    logger.success("Валидация конвейера прошла успешно")

  def index_documents(self, new_docs: Optional[List[str]] = None):
    # Обновляем список документов и сбрасваем состояние
    if new_docs is not None:
      self.documents = new_docs
      logger.info(f"Документы были заменены")

    self.raw_documents = self.documents.copy()
    docs = self.documents.copy()
    self.chunk_to_doc_map = list(range(len(docs)))
    self.raw_chunks = None

    for stage in self.stages:
      if isinstance(stage, ChunkingStage):
        temp_state = RagState(documents=docs, raw_documents=self.raw_documents)
        temp_state = stage.run(temp_state)
        docs = temp_state.documents
        self.raw_chunks=temp_state.raw_chunks
        self.chunk_to_doc_map = temp_state.chunk_to_doc_map
      if isinstance(stage, PreprocessingStage):
        temp_state = RagState(documents=docs)
        temp_state = stage.run(temp_state)
        docs = temp_state.documents
      if isinstance(stage, RetrievalStage):
        stage.index_documents(docs)
    self._processed_docs = docs
    
  def run(self, query: str):
    if not self._processed_docs:
      self.index_documents()

    state = RagState(
        query=query,
        documents=self._processed_docs,
        raw_chunks=self.raw_chunks,
        raw_documents=self.raw_documents,
        topk=self.topk,
        chunk_to_doc_map=self.chunk_to_doc_map
    )

    try:
      for i, stage in enumerate(self.stages):
          if isinstance(stage, ChunkingStage):
            continue
          logger.info(f"Стадия {i+1}/{len(self.stages)}: {stage.get_name()}")
          state = stage.run(state)
      logger.success("Пайплайн успешно завершен")
    except Exception as e:
        logger.error(f"Ошибка при выполнении пайплайна: {e}")
        state.error = str(e)
        raise
    return state

  def run_batch(self, queries: List[str]):
    if not self._processed_docs:
      self.index_documents()

    states = [
        RagState(query=query, documents=self.documents, raw_chunks=self.raw_chunks, raw_documents=self.raw_documents, topk=self.topk, chunk_to_doc_map=self.chunk_to_doc_map)
        for query in queries
    ]
    logger.info("Запуск конвейера в пакетном режиме")
    for i, stage in enumerate(self.stages):
      if isinstance(stage, ChunkingStage):
        continue
      logger.info(f"Стадия {i+1}/{len(self.stages)}: {stage.get_name()}")
      states = stage.run_batch(states)
    return states

  def run_states(self, states: List[RagState]) -> List[RagState]:
    if not self._processed_docs:
        self.index_documents()
    logger.info("Запуск конвейера в режиме состояний")
    for state in states:
      if state.raw_documents is None:
        state.raw_documents = state.documents.copy()
      if state.chunk_to_doc_map is None and self.chunk_to_doc_map is not None:
        state.chunk_to_doc_map = self.chunk_to_doc_map.copy()
      if state.raw_chunks is None and self.raw_chunks is not None:
        state.raw_chunks = self.raw_chunks.copy()
    for i, stage in enumerate(self.stages):
        logger.info(f"Стадия {i+1}/{len(self.stages)}: {stage.get_name()}")
        states = stage.run_batch(states)
    return states