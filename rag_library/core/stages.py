import os
import openai
from copy import deepcopy
from abc import ABC, abstractmethod
from typing import  List, Any, Dict, Optional
from rag_library.core.states import RagState, RetrievalMetrics, GeneratedAnswer
from rag_library.evaluators import RetrievalEvaluator, GenerateEvaluator
from rag_library.core.provider import Chunker, TextProcessor
from rag_library.core.provider import Strategy
from rag_library.search_strategies import (DenseRetrievalStrategy, SparseRetrievalStrategy, MultiVectorRetrievalStrategy, RerankerStrategy, HybridRetrievalStrategy)
from rag_library.logger import logger
from tqdm import tqdm

class Stage(ABC):
  """Абстратктный класс стадии RAG"""
  def __init__(self):
    self.required_params: List[str] = []
    self.optional_params: List[str] = []
    self.output_params: List[str] = []
    self.stage_name: str = self.__class__.__name__

  def validate_state(self, state: RagState):
    """Проверка наличия обязательных полей"""
    missing = [k for k in self.required_params if getattr(state, k, None) is None]
    if missing:
        raise ValueError(f"{self.__class__.__name__}: не обладает ключом {missing}")

  def get_name(self) -> str:
    return self.stage_name

  @abstractmethod
  def run(self, stage: RagState) -> RagState:
    """Запуск этапа на одном состоянии"""
    pass

  @abstractmethod
  def run_batch(self, stages: List[RagState]) -> List[RagState]:
    """Запуск этапа на пакете состояний"""
    pass

# -------------------Стадия чанкования -----------------
class ChunkingStage(Stage):
    """Стадия разбиения документов на чанки"""

    def __init__(self, chunker: Chunker):
        super().__init__()
        self.chunker = chunker
        self.required_params = ["documents"]
        self.optional_params = []
        self.output_params = ["documents", "chunk_to_doc_map"]

    def run(self, state: RagState) -> RagState:
        self.validate_state(state)
        len_before = len(state.documents)
        if not state.documents:
            raise ValueError("Список документов пуст")
       
        all_chunks = []
        raw_chunks = []
        chunk_to_doc_map = []
        
        for doc_idx, doc in tqdm(enumerate(state.documents)):
            chunks = self.chunker.chunk(doc)
            all_chunks.extend(chunks)
            chunk_to_doc_map.extend([doc_idx] * len(chunks))
        
        for doc_idx, doc in enumerate(state.raw_documents or state.documents):
            chunks = self.chunker.chunk(doc)
            raw_chunks.extend(chunks)
        
        state.chunk_to_doc_map = chunk_to_doc_map
        state.raw_chunks = raw_chunks
        state.documents = all_chunks
        
        return state

    def run_batch(self, states: List[RagState]) -> List[RagState]:
        return [self.run(state) for state in states]
  
# -------------------Стадия предобработки -----------------
class PreprocessingStage(Stage):
  """Стадия подготовки документов"""
  def __init__(self, processors: List[TextProcessor], process_query = False):
    super().__init__()
    self.processors = processors
    self.process_query = process_query
    self.required_params = ["documents"]
    self.optional_params = ["query"]
    self.output_params = ["documents", "query", "raw_documents", "raw_query"]

  def run(self, state: RagState) -> dict:
    self.validate_state(state)

    if not state.documents:
        raise ValueError("Список документов не может быть пустым")

    processed_docs = state.documents.copy()
    for processor in self.processors:
        processed_docs = [processor.process(doc) for doc in processed_docs]
    state.documents = processed_docs
    if self.process_query and state.query:
      processed_query = state.query
      for processor in self.processors:
          processed_query = processor.process(processed_query)
      state.query = processed_query
    return state

  def run_batch(self, states: List[RagState]) -> List[RagState]:
    for state in states:
      self.validate_state(state)
    return [self.run(state) for state in states]

# -------------------Стадия извлечения контекста -----------------
class RetrievalStage(Stage):
  """Стадия извлечения контекста"""
  def __init__(self, strategy_type = "dense", strategy_params: Dict[str, Any] = None):
    super().__init__()
    self.strategy_type = strategy_type
    self.strategy_params = strategy_params or {}
    self.required_params = ["query"]
    self.optional_params = ["topk"]
    self.output_params = ["retrieved_docs"]
    self.available_strategies = {
      "dense": DenseRetrievalStrategy,
      "sparse": SparseRetrievalStrategy,
      "hybrid": HybridRetrievalStrategy,
      "multivector": MultiVectorRetrievalStrategy,
      "rerank": RerankerStrategy,
    }
    self.strategy = self._create_strategy()

  def add_available_strategy(self, strategy_name: str, strategy: Strategy):
    self.available_strategies[strategy_name] = strategy
    logger.info(f"Добавлена стратегия: {strategy_name} -> {strategy.__name__}")

  def _create_strategy(self):
    strategy_class = self.available_strategies.get(self.strategy_type)
    if not strategy_class:
      raise ValueError(f"Неизвестная стратегия поиска: {self.strategy_type}. Список доступных стратегий: {self.available_strategies}")
    try:
      return strategy_class(**self.strategy_params)
    except Exception as e:
      logger.error(f"Ошибка создания стратегии {self.strategy_type}: {e}")
      raise ValueError(f"Ошибка создания стратегии {self.strategy_type}: {e}")

  def index_documents(self, documents: List[str]) -> None:
    self.strategy.index_documents(documents)

  def run(self, state: RagState) -> RagState:
    self.validate_state(state)
    return self.strategy.run(state)

  def run_batch(self, states: RagState) -> List[RagState]:
    for state in states:
      self.validate_state(state)
    return self.strategy.run_batch(states)

# -------------------Стадия генерации -----------------
class GenerationStage(Stage):
  def __init__(
      self,
      api_key: Optional[str] = "",
      system_prompt: Optional[str] = None,
      model_name: str = "nvidia/nemotron-3-super-120b-a12b:free",
      model_url: str = "https://openrouter.ai/api/v1",
      temperature: float = 0.7,
      max_tokens: int = 512,
      top_p: float = 0.9,

  ):
    super().__init__()

    self.required_params = ["query"]
    self.optional_params = ["retrieved_docs"]
    self.output_params = ["answer"]

    self.model_name = model_name
    self.model_url = model_url
    self.params = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
    }

    self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not self.api_key:
            logger.warning("OPENROUTER_API_KEY не задан")

    if system_prompt is not None:
      self.system_prompt = system_prompt
    else:
      self.system_prompt = """
        Ты - ассистент, который четко и вежливо отвечает на вопросы пользователя.
        Отвечать необходимо только на русском языке.
        Правила:
        1. Отвечай кратко и по существу
        """
    try:
      self.client = openai.OpenAI(
          base_url=model_url,
          api_key=self.api_key,
          timeout=60.0,
          max_retries=2,

      )
    except Exception as e:
      logger.error(f"Ошибка инициализации клиента генеративной модели: {e}")


  def _create_prompt(self, context: List[str], query: str) -> str:
    if not context:
      context = "Контекст пуст"
    context = "\n\n".join(context)

    query_part = f"""
          Контекст: {context}
          Вопрос: {query}
          """
    return [
        {"role": "system", "content": self.system_prompt},
        {"role": "user", "content": query_part},
    ]

  def run(self, state: dict):
    logger.info("Генерация ответа...")
    self.validate_state(state)

    if not state.query:
      raise ValueError("Запрос не может быть пустым")
    if not state.retrieved_docs:
      logger.warning("Нет документов для генерация, контекст не будет перед")

    contexts = []
    if state.retrieved_docs is not None:
      contexts = [doc.data for doc in state.retrieved_docs]

    try:
      response = self.client.chat.completions.create(
          model=self.model_name,
          messages=self._create_prompt(contexts, state.query),
          **self.params,
      )
      if response.choices and len(response.choices) > 0:
          answer_text = response.choices[0].message.content
          finish_reason = response.choices[0].finish_reason

          logger.success(f"Генерация завершена (reason: {finish_reason})")
          logger.info(f"Ответ: {answer_text[:100]}...")
      else:
          answer_text = "Не удалось получить ответ от модели"
          finish_reason = "error"
          logger.error("Пустой ответ от API")

      state.answer = GeneratedAnswer(
        text=answer_text,
        token_num=response.usage.total_tokens if response.usage else None,
        model_name=response.model,
      )
    except openai.APIError as e:
      logger.error(f"API ошибка: {e}")
      state.answer = GeneratedAnswer(
          text=f"Ошибка API: {str(e)}",
          token_num=None,
          model_name=self.model_name,
      )
      state.error = str(e)
    except openai.Timeout as e:
      self.logger.error(f"Таймаут API: {e}")
      state.answer = GeneratedAnswer(
          text="Превышено время ожидания ответа от API",
          model_name=self.model_name,
          token_num=None,
      )
      state.error = str(e)
    except openai.RateLimitError as e:
      self.logger.error(f"Превышен лимит запросов: {e}")
      state.answer = GeneratedAnswer(
          text="Превышен лимит запросов. Попробуйте позже.",
          model_name=self.model_name,
          token_num=None,
      )
      state.error = str(e)
    except Exception as e:
        self.logger.error(f"Неизвестная ошибка: {e}")
        state.answer = GeneratedAnswer(
          text=f"Ошибка генерации: {str(e)}",
          model_name=self.model_name,
          token_num=None,
        )
        state.error = str(e)
    return state

  def run_batch(self, states: dict):
    for i, state in enumerate(states):
      logger.info(f"Обработка запроса {i+1}/{len(states)}")
      states[i] = self.run(state)
    return states


class RetrievalEvaluationStage(Stage):
    def __init__(self, k_vals: List[int] = [3]):
        super().__init__()
        self.required_params = ["retrieved_docs"]
        self.optional_params = []
        self.output_params = ["search_metrics"]
        self.k_vals = k_vals
        self.evaluator = RetrievalEvaluator(k_vals=self.k_vals)

    def run(self, state: RagState):
      self.validate_state(state)
      if not state.retrieved_docs:
          raise ValueError("Отсутствуют извлеченные документы")

      relevant_ids = state.relevant_ids
      if not relevant_ids:
          raise ValueError(f"Отсутствует эталонный контекст для запроса: {state.query}")

      if state.chunk_to_doc_map:
          retrieved_doc_ids = []
          for doc in state.retrieved_docs:
              if doc.doc_id < len(state.chunk_to_doc_map):
                  retrieved_doc_ids.append(state.chunk_to_doc_map[doc.doc_id])
              else:
                  retrieved_doc_ids.append(doc.doc_id)
          retrieved_doc_ids_unique = list(dict.fromkeys(retrieved_doc_ids))
      else:
          retrieved_doc_ids_unique = [doc.doc_id for doc in state.retrieved_docs]

      state.search_metrics = self.evaluator.evaluate(retrieved_doc_ids_unique, relevant_ids)
      return state

    def run_batch(self, states: List[RagState]):
        search_metrics_store = []
        logger.info("Запуск пакетной оценки поиска...")
        results = []
        for state in states:
            evaluated_state = self.run(state)
            results.append(evaluated_state)
            if evaluated_state.search_metrics:
                search_metrics_store.append(evaluated_state.search_metrics)
        if search_metrics_store:
            self._calculate_avg_metrics(search_metrics_store)
        return results

    def _calculate_avg_metrics(self, search_metrics_store: List[RetrievalMetrics]):
        if not search_metrics_store:
            return
        N = len(search_metrics_store)
        avg_mrr = sum(m.mrr for m in search_metrics_store) / N
        avg_precision = {}
        avg_recall = {}
        avg_ndcg = {}
        for k in self.k_vals:
            avg_precision[k] = sum(m.precision.get(k, 0) for m in search_metrics_store) / N
            avg_recall[k] = sum(m.recall.get(k, 0) for m in search_metrics_store) / N
            avg_ndcg[k] = sum(m.ndcg.get(k, 0) for m in search_metrics_store) / N
        
        logger.info("Агрегированные метрики по пакетному запуску:")
        logger.info(f"\tКоличество запросов: {N}")
        logger.info(f"\tMRR: {avg_mrr:.4f}")
        logger.info("-"*20)
        for k in self.k_vals:
            logger.info(f"Precision@{k}: {avg_precision[k]:.3f}")
            logger.info(f"Recall@{k}: {avg_recall[k]:.3f}")
            logger.info(f"NDCG@{k}: {avg_ndcg[k]:.3f}")
            logger.info("-"*20)


class GenerationEvaluateStage(Stage):
  """Стадия оценки генерации"""
  def __init__(
      self,
      llm_name: str = "nvidia/nemotron-3-super-120b-a12b:free",
      llm_api: str = "https://openrouter.ai/api/v1",
      api_key: str = "",
      metrics: List = None,
  ):
    super().__init__()
    self.required_params = ["query", "answer", "ground_truth_answer"]
    self.optional_params = []
    self.output_params = ["generation_metrics"]

    self.evaluator = GenerateEvaluator(
      llm_name=llm_name,
      llm_api=llm_api,
      api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY"),
      metrics=metrics,
    )

  def run(self, state: RagState) -> RagState:
    self.validate_state(state)

    if not state.answer:
      raise ValueError("Нет сгенерированного ответа, невозможно провести оценку")
    ground_truth = state.ground_truth_answer
    metrics = self.evaluator.evaluate(state, ground_truth=ground_truth)
    state.generation_metrics = metrics
    logger.success(f"Оценка генерации для запроса \"{state.query[:30]}\":")
    logger.info(f"  {metrics}")
    return state

  def run_batch(self, states: List[RagState]) -> List[RagState]:
    logger.info(f"Пакетная оценка генерации для {len(states)} запросов")
    ground_truths_list = [s.ground_truth_answer for s in states]
    
    has_context = states[0].retrieved_docs is not None and len(states[0].retrieved_docs) > 0
    
    if has_context:
        all_metrics = self.evaluator.evaluate_batch(states, ground_truths=ground_truths_list)
    else:
        all_metrics = self.evaluator.evaluate_no_context(states, ground_truths=ground_truths_list)
    
    for i, state in enumerate(states):
        if state.answer:
            state.generation_metrics = all_metrics[i]
    
    return states