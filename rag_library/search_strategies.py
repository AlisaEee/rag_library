import faiss
import torch
import numpy as np
from typing import List
from rank_bm25 import BM25Okapi
from FlagEmbedding import BGEM3FlagModel
from sentence_transformers import SentenceTransformer, CrossEncoder
from rag_library.core.provider import Strategy
from rag_library.core.states import RagState, RetrievedDocument
from rag_library.logger import logger

class DenseRetrievalStrategy(Strategy):
  """Стратегия плотного векторного поиска """
  def __init__(self, model=None, model_name: str = None) -> None:
    super().__init__()
    self.index = None
    try:
      if model is not None:
        self.model = model
        self.model_name = model_name or "unknown"
        logger.info("Используем предоставленную модель...")
      else:
        # Загрузка модели по умолчанию
        self.model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        self.model = SentenceTransformer(self.model_name)
        logger.info(f"Используем модель по умолчанию ({self.model_name})...")
    except Exception as e:
      logger.error(f"Ошибка загрузки модели")
      raise RuntimeError(f"Ошибка загрузки модели: {e}")

  def _to_numpy(self, x):
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if isinstance(x, list):
        return np.array(x)
    return x

  def _encode(self, texts: List[str], is_query: bool) -> np.ndarray:
    if hasattr(self.model, 'encode'):
      return self.model.encode(texts)
    elif is_query and hasattr(self.model, 'encode_queries'):
      return self.model.encode_queries(texts)
    elif not is_query and hasattr(self.model, 'encode_documents'):
      return self.model.encode_documents(texts)
    elif hasattr(self.model,'__call__'):
      inputs = self.model.tokenizer(texts,return_tensors='pt', padding=True)
      outputs = self.model(**inputs)
      embs = outputs.last_hidden_state.mean(dim=1)
      return embs.detach().numpy()
    elif hasattr(self.model, 'encode') and hasattr(self.model.encode(texts), 'get'):
      result = self.model.encode(texts, return_dense=True)
      if isinstance(result, dict) and 'dense_vecs' in result:
        return result['dense_vecs']
    else:
      raise RuntimeError(f"Модель {self.model_name} не поддерживается")

  def index_documents(self, documents: List[str]) -> None:

    if not documents:
        raise ValueError("Список документов пуст, невозможно проиндексировать")
    self.documents = documents

    self.embeddings = self._to_numpy(self._encode(documents, is_query=False))
    self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
    self.embeddings = self.embeddings.copy()
    faiss.normalize_L2(self.embeddings)
    self.index.add(self.embeddings)
    logger.success(f"Индексация документов завершена успешно")

  def run(self, state: RagState) -> RagState:
    if not state.query:
      logger.error("Запрос не может быть пустым")
      raise ValueError("Запрос не может быть пустым")
    if self.index is None:
      logger.error("Документы не были проиндексированы, метод index_documents() не был вызван")
      raise RuntimeError("Документы не были проиндексированы, метод index_documents() не был вызван")

    query_emb = self._encode([state.query], is_query=True)[0]
    query_emb = query_emb.reshape(1, -1)
    faiss.normalize_L2(query_emb)

    score, idx = self.index.search(query_emb, state.topk)

    contexts = []
    for id, score in zip(idx[0],score[0]):
      if id != -1:
        original_doc_id = state.chunk_to_doc_map[id]
        chunk_text = state.raw_chunks[id] if state.raw_chunks else state.raw_documents[id]

        contexts.append(RetrievedDocument(
          doc_id = original_doc_id,
          data = chunk_text,
          score = score,
        ))
    state.retrieved_docs = contexts
    #logger.success(f"Извлечение контекста завершено успешно для запроса \"{state.query[:50]}\". Найдено {len(contexts)} документов")
    return state

  def run_batch(self, states: RagState) -> List[RagState]:
    if self.index is None:
      raise RuntimeError("Документы не были проиндексированы, метод index_documents() не был вызван")

    queries = [state.query for state in states]
    topk = states[0].topk if states else 3
    query_emb = self._encode(queries, is_query=True)
    faiss.normalize_L2(query_emb)

    scores, idxs = self.index.search(query_emb, topk)

    for i, state in enumerate(states):
      contexts = []
      for id, score in zip(idxs[i],scores[i]):
        if id != -1:
          original_doc_id = state.chunk_to_doc_map[id]
          chunk_text = state.raw_chunks[id] if state.raw_chunks else state.raw_documents[id]

          contexts.append(RetrievedDocument(
            doc_id = original_doc_id,
            data = chunk_text,
            score = score,
          ))
      state.retrieved_docs = contexts
    logger.success("Пакетное извлечение контекста завершено успешно")
    return states

class SparseRetrievalStrategy(Strategy):
  """Стратегия разреженного поиска """
  def __init__(self, model=None, model_name: str = None) -> None:
    super().__init__()
    try:
      if model is not None:
          self.model = model
          self.model_name = model_name or "unknown"
      else:
          self.model_name = "BAAI/bge-m3"
          logger.info(f"Загрузка модели по умолчанию: {self.model_name}")
          self.model = BGEM3FlagModel(self.model_name, use_fp16=False)
      self.embeddings = None
    except Exception as e:
      logger.error(f"Ошибка загрузки модели {self.model_name}: {e}")
      raise RuntimeError(f"Не удалось загрузить модель: {e}")


  def _encode(self, texts: List[str], is_query = False):
    try: # BGE-M3
      result = self.model.encode(texts, return_sparse=True)
      return result['lexical_weights']
    except:
      try: # SPLADE
        return self.model.encode(texts)
      except:
        raise RuntimeError(f"Модель {self.model_name} не поддерживает разреженное кодирование")

  def index_documents(self, documents: List[str]) -> None:
    if not documents:
            raise ValueError("Список документов пуст, невозможно проиндексировать")
    self.documents = documents
    try:
      self.embeddings = self._encode(documents)
      logger.success(f"Индексация документов завершена успешно")
    except Exception as e:
        logger.error(f"Ошибка индексации: {e}")
        raise

  def _search(self, query_emb, topk: int):
    results = []
    for document_emb in self.embeddings:
      if hasattr(self.model, 'compute_lexical_matching_score'):
        results.append(self.model.compute_lexical_matching_score(query_emb, document_emb))
      elif hasattr(query_emb, 'dot'):
        results.append(query_emb.dot(document_emb))
      elif isinstance(query_emb, dict) and isinstance(document_emb, dict):
        score = sum(query_emb.get(k, 0) * document_emb.get(k, 0) for k in query_emb)
        results.append(score)
      else:
        raise RuntimeError("Не удалось выпонить поиск. Модель не подходит для разреенного поиска.")
    top_doc_idxs = sorted(range(len(results)), key = lambda i: results[i], reverse=True)[:topk]
    top_docs = [(id, results[id])for id in top_doc_idxs if results[id] > 0]
    return top_docs

  def run(self, state: RagState) -> RagState:
    if not self.embeddings:
      raise RuntimeError("Документы не были проиндексированы, метод index_documents() не был вызван")
    if not state.query:
      raise ValueError("Запрос не может быть пустым")

    query = state.query
    topk = min(state.topk, len(self.documents))
    query_emb = self._encode([query], is_query=True)

    if isinstance(query_emb,list):
      query_emb = query_emb[0]

    scores = self._search(query_emb, topk)

    contexts = []
    for id, score in scores:
      if id != -1:
        original_doc_id = state.chunk_to_doc_map[id]
        chunk_text = state.raw_chunks[id] if state.raw_chunks else state.raw_documents[id]

        contexts.append(RetrievedDocument(
          doc_id = original_doc_id,
          data = chunk_text,
          score = score,
        ))
    
    state.retrieved_docs = contexts
    return state

  def run_batch(self, states: List[RagState]) -> List[RagState]:
    if not self.embeddings:
      raise RuntimeError("Документы не были проиндексированы, метод index_documents() не был вызван")

    queries = []
    for state in states:
      if state.query:
        queries.append(state.query)
      else:
        raise ValueError("Запрос не может быть пустым")
    topk = states[0].topk if states else 3
    queries_emb = self._encode(queries, is_query=True)

    all_contexts = []
    for i, (state, query_emb) in enumerate(zip(states, queries_emb)):

      if isinstance(query_emb,list):
        query_emb = query_emb[0]

      scores = self._search(query_emb, topk)

      contexts = []
      for id, score in scores:
        if id != -1:
          original_doc_id = state.chunk_to_doc_map[id]
          chunk_text = state.raw_chunks[id] if state.raw_chunks else state.raw_documents[id]
          contexts.append(RetrievedDocument(
            doc_id = original_doc_id,
            data = chunk_text,
            score = score,
          ))
      state.retrieved_docs = contexts
    return states

class MultiVectorRetrievalStrategy(Strategy):
  """Стратегия многомерного поиска"""
  def __init__(self, model=None, model_name: str = None) -> None:
    super().__init__()
    self.index = None
    self.colbert_index = None
    if model is not None:
        self.model = model
        self.model_name = model_name or "unknown"
    else:
        try:
          self.model_name = "BAAI/bge-m3"
          self.model = BGEM3FlagModel(self.model_name, use_fp16=False)
        except Exception as e:
          logger.error(f"Ошибка загрузки модели {self.model_name}: {e}")
          raise RuntimeError(f"Не удалось загрузить модель: {e}")
        
  def _encode(self, texts: List[str], is_query = False):
    try: # BGE-M3
      result = self.model.encode(texts, return_dense=False, return_sparse=False, return_colbert_vecs=True)
      return result['colbert_vecs']
    except:
      raise RuntimeError(f"Модель {self.model_name} не поддерживает разреженное кодирование")

  def _compute_score(self, query_emb, doc_emb) -> float:
      similarity_matrix = np.dot(query_emb, doc_emb.T)
      max_sim_per_token = np.max(similarity_matrix, axis=1)
      return float(np.sum(max_sim_per_token))

  def index_documents(self, documents: List[str]) -> None:
    if not documents:
      raise ValueError("Список документов пуст, невозможно проиндексировать")
    logger.info(f"Начало индексации {len(documents)} документов для многомерного поиска")
    self.documents = documents
    try:
      self.embeddings = self._encode(documents)
    except Exception as e:
      logger.error(f"Ошибка индексации: {e}")
      raise

  def _search(self, query_emb, topk: int):
    results = []

    for idx, doc_emb in enumerate(self.embeddings):
        score = self._compute_score(query_emb, doc_emb)
        results.append((idx, score))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:topk]

  def run(self, state: RagState) -> RagState:
    if not state.query:
      logger.error("Запрос не может быть пустым")
      raise ValueError("Запрос не может быть пустым")
    if self.embeddings is None:
      logger.error("Документы не проиндексированы")
      raise RuntimeError("Документы не проиндексированы. Вызовите index_documents()")
    logger.info(f"Поиск для запроса: {state.query[:50]}...")

    query_emb = self._encode([state.query], is_query=True)
    if isinstance(query_emb, list):
        query_emb = query_emb[0]

    topk = min(state.topk, len(self.documents))
    scores = self._search(query_emb, topk)

    contexts = []
    for chunk_idx, score in scores:
        if state.raw_chunks and chunk_idx < len(state.raw_chunks):
            chunk_text = state.raw_chunks[chunk_idx]
        elif state.raw_documents and chunk_idx < len(state.raw_documents):
            chunk_text = state.raw_documents[chunk_idx]
        else:
            chunk_text = self.documents[chunk_idx] if chunk_idx < len(self.documents) else f"[Чанк {chunk_idx}]"
        
        contexts.append(RetrievedDocument(
            doc_id=chunk_idx,
            data=chunk_text,
            score=score,
        ))

    state.retrieved_docs = contexts
    logger.success(f"Найдено {len(contexts)} документов")
    return state

  def run_batch(self, states: List[RagState]) -> List[RagState]:
    if self.embeddings is None:
      raise RuntimeError("Документы не проиндексированы")

    logger.info(f"Пакетный поиск для {len(states)} запросов")
    queries_emb = self._encode([state.query for state in states], is_query=True)

    for i, (state, query_emb) in enumerate(zip(states, queries_emb)):
        if isinstance(query_emb, list):
            query_emb = query_emb[0]

        topk = min(state.topk, len(self.documents))
        scores = self._search(query_emb, topk)

        contexts = []
        for doc_idx, score in scores:
            original_doc_id = state.chunk_to_doc_map[doc_idx]
            chunk_text = state.raw_chunks[doc_idx] if state.raw_chunks else state.raw_documents[doc_idx]

            contexts.append(RetrievedDocument(
              doc_id = original_doc_id,
              data = chunk_text,
              score = score,
            ))

        state.retrieved_docs = contexts
    return states

class HybridRetrievalStrategy(Strategy):
    """Стратегия гибридного поиска"""

    def __init__(
        self,
        dense_model=None,
        fusion_method: str = "linear",
        alpha: float = 0.5,
        rrf_k: int = 60,
        reranker = None,
        topk_dense: int = 3,
        topk_sparse: int = 3,
        topk_rerank: int = 3,
    ):
        super().__init__()

        self.fusion_method = fusion_method
        self.alpha = alpha
        self.rrf_k = rrf_k
        self.topk_dense = topk_dense
        self.topk_sparse = topk_sparse
        self.sparse_index = None

        if dense_model is not None:
            self.dense = DenseRetrievalStrategy(model=dense_model)
        else:
            self.dense = DenseRetrievalStrategy()

        if fusion_method == "rerank" and reranker:
          self.reranker = reranker
        else:
          self.reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")

    def index_documents(self, documents: List[str]) -> None:
        if not documents:
            raise ValueError("Список документов пуст, невозможно проиндексировать")

        self.documents = documents
        self.dense.index_documents(documents)
        try:
            tokenized_docs = [doc.lower().split() for doc in documents]
            self.sparse_index = BM25Okapi(tokenized_docs)
        except Exception as e:
            logger.error(f"Ошибка создания BM25: {e}")
            raise

    def _sparse_search(self, query: str, k: int) -> List[tuple]:
        """Поиск через разреженные вектора"""
        if self.sparse_index is None:
            raise RuntimeError("BM25 индекс не инициализирован")

        tokenized_query = query.lower().split()
        scores = self.sparse_index.get_scores(tokenized_query)

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(idx, scores[idx]) for idx in top_indices if scores[idx] > 0]

    def _linear_fusion(self, dense_scores: List[tuple], bm25_scores: List[tuple], k: int) -> List[tuple]:
        """Линейная комбинация нормализованных оценок"""
        combined = {}

        if dense_scores:
            max_dense = max(s for _, s in dense_scores)
            min_dense = min(s for _, s in dense_scores)
            if max_dense > min_dense:
                for doc_id, score in dense_scores:
                    norm_score = (score - min_dense) / (max_dense - min_dense)
                    combined[doc_id] = self.alpha * norm_score
            else:
                for doc_id, score in dense_scores:
                    combined[doc_id] = self.alpha * 1.0

        if bm25_scores:
            max_bm25 = max(s for _, s in bm25_scores)
            min_bm25 = min(s for _, s in bm25_scores)
            if max_bm25 > min_bm25:
                for doc_id, score in bm25_scores:
                    norm_score = (score - min_bm25) / (max_bm25 - min_bm25)
                    combined[doc_id] = combined.get(doc_id, 0) + (1 - self.alpha) * norm_score
            else:
                for doc_id, score in bm25_scores:
                    combined[doc_id] = combined.get(doc_id, 0) + (1 - self.alpha) * 1.0

        sorted_results = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:k]

    def _rrf_fusion(self, dense_scores: List[tuple], bm25_scores: List[tuple], k: int) -> List[tuple]:
        """Reciprocal Rank Fusion (RRF)"""
        rrf_scores = {}

        for rank, (doc_id, _) in enumerate(dense_scores, 1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (self.rrf_k + rank)

        for rank, (doc_id, _) in enumerate(bm25_scores, 1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (self.rrf_k + rank)

        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:k]

    def _rerank(self, query: str, candidates: List[tuple]) -> List[tuple]:
        if not candidates or not self.use_reranker:
            return candidates

        pairs = [(query, self.documents[doc_id]) for doc_id, _ in candidates[:self.topk_rerank]]
        scores = self.reranker.predict(pairs)

        reranked = [(doc_id, float(score)) for (doc_id, _), score in zip(candidates[:self.topk_rerank], scores)]

        other = candidates[self.topk_rerank:]
        combined = reranked + other
        combined.sort(key=lambda x: x[1], reverse=True)

        return combined

    def run(self, state: RagState) -> RagState:
        if not state.query:
            raise ValueError("Запрос не может быть пустым")

        if self.documents is None:
            raise RuntimeError("Документы не проиндексированы. Вызовите index_documents()")
        
        dense_state = self.dense.run(RagState(
          query=state.query, 
          topk=self.topk_dense,
          documents=state.documents,
          raw_documents=state.raw_documents,
          raw_chunks=state.raw_chunks,
          chunk_to_doc_map=state.chunk_to_doc_map,
      ))
        dense_results = [(doc.doc_id, doc.score) for doc in dense_state.retrieved_docs]

        bm25_results = self._sparse_search(state.query, self.topk_sparse)

        if self.fusion_method == "linear":
            fused = self._linear_fusion(dense_results, bm25_results, state.topk)
        elif self.fusion_method == "rrf":
            fused = self._rrf_fusion(dense_results, bm25_results, state.topk)
        
        else:
            raise ValueError(f"Неизвестный метод объединения: {self.fusion_method}")

        contexts = []
        for doc_idx, score in fused:
            original_doc_id = state.chunk_to_doc_map[doc_idx]
            chunk_text = state.raw_chunks[doc_idx] if state.raw_chunks else state.raw_documents[doc_idx]

            contexts.append(RetrievedDocument(
              doc_id = original_doc_id,
              data = chunk_text,
              score = float(score),
            ))

        state.retrieved_docs = contexts
        logger.success(f"Найдено {len(contexts)} документов")
        return state

    def run_batch(self, states: List[RagState]) -> List[RagState]:
        logger.info(f"Пакетный поиск для {len(states)} запросов")
        return [self.run(state) for state in states]

   
class RerankerStrategy(Strategy):
  """Стратегия ранжирования"""

  def __init__(
      self,
      base_strategy: str = "dense",
      reranker = None,
      topk_rerank: int = 3,
      **kwargs,
  ):
    super().__init__()
    base_strategy_params=kwargs
    self.base_strategy = base_strategy
    self.reranker = reranker
    self.topk_rerank = topk_rerank
    self.base_strategy_params = base_strategy_params
    if base_strategy == "dense":
        self.base_strategy = DenseRetrievalStrategy(**base_strategy_params)
    elif base_strategy == "sparse":
        self.base_strategy = SparseRetrievalStrategy(**base_strategy_params)
    elif base_strategy == "hybrid":
        self.base_strategy = HybridRetrievalStrategy(**base_strategy_params)
    elif base_strategy == "multivector":
        self.base_strategy = MultiVectorRetrievalStrategy(**base_strategy_params)
    else:
        raise ValueError(f"Неизвестная стратегия поиска")
    if reranker is None:
      self.reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    else:
      self.reranker = reranker

  def index_documents(self, documents: List[str]) -> None:
    self.documents = documents
    self.base_strategy.index_documents(documents)

  def _rerank(self, query: str, candidates: List[RetrievedDocument]):
    pairs = [(query, doc.data) for doc in candidates]
    scores = self.reranker.predict(pairs)
    for i, score in enumerate(scores):
      candidates[i].score = float(score)
    candidates.sort(key=lambda x: x.score, reverse=True)
    return candidates

  def run(self, state: RagState) -> RagState:
    state = self.base_strategy.run(state)
    candidates_to_rerank = state.retrieved_docs[:self.topk_rerank]
    reranked = self._rerank(state.query, candidates_to_rerank)
    state.retrieved_docs = reranked[:self.topk_rerank]
    return state

  def run_batch(self, states: List[RagState]) -> List[RagState]:
    return [self.run(state) for state in states]