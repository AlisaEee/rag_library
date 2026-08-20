import os
from typing import List
from rag_library.core.states import RetrievalMetrics, GenerationMetrics, RagState
from ragas.llms import LangchainLLMWrapper
from ragas import evaluate
from langchain_openai import ChatOpenAI
from datasets import Dataset
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.embeddings import HuggingFaceEmbeddings as LangchainHuggingFaceEmbeddings
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall, answer_correctness, answer_similarity

# ------------------- Поиск ------------------------
class RetrievalEvaluator:
  """Оценщик метрик поиска"""
  def __init__(self, k_vals: List[int] = [3]):
    self.k_vals = k_vals

  def evaluate(
      self,
      retrieved_ids: List[int],
      relevant_ids: List[int]
  ) -> RetrievalMetrics:
    if not retrieved_ids:
      raise ValueError("Отсутствуют извлеченнные документы. Невозможно провести оценку поиска. Проверьте структуру RAG")

    if not relevant_ids:
      raise ValueError("Отсутствуют список эталонного контекста. Невозможно провести оценку поиска.")

    metrics = RetrievalMetrics(k_vals = self.k_vals)
    metrics.mrr = self._compute_mrr(retrieved_ids, relevant_ids)

    for k in self.k_vals:
      metrics.precision[k] = self._compute_precision_k(retrieved_ids, relevant_ids, k)
      metrics.recall[k] = self._compute_recall_k(retrieved_ids, relevant_ids, k)
      metrics.ndcg[k] = self._compute_ndcg_k(retrieved_ids, relevant_ids, k)
    return metrics

  @staticmethod
  def _compute_mrr(retrieved_ids, relevant_ids):
    """MRR (Mean Reciprocal Rank)"""
    for i, doc_id in enumerate(retrieved_ids, 1):
      if doc_id in relevant_ids:
        return 1.0 / i
    return 0.0

  @staticmethod
  def _compute_precision_k(retrieved_ids, relevant_ids, k):
    """Precision@k"""
    if k <= 0 or not retrieved_ids:
      return 0.0
    topk = retrieved_ids[:min(k, len(retrieved_ids))]
    precision = sum(1 for doc_id in topk if doc_id in relevant_ids) / min(k, len(retrieved_ids))
    return precision

  @staticmethod
  def _compute_recall_k(retrieved_ids, relevant_ids, k):
    """Recall@k"""
    if k <= 0 or not retrieved_ids:
      return 0.0
    topk = retrieved_ids[:min(k, len(retrieved_ids))]
    recall = sum(1 for doc_id in topk if doc_id in relevant_ids) / len(relevant_ids)
    return recall

  @staticmethod
  def _compute_ndcg_k(retrieved_ids, relevant_ids, k):
    """NDCG@k (Normalized Discounted Comulative Gain)"""
    if k <= 0 or not retrieved_ids:
      return 0.0
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_ids[:k], 1):
      rel = 1.0 if doc_id in relevant_ids else 0.0
      dcg += rel/(i+1)
    ideal_ids =  relevant_ids + [i for i in retrieved_ids if i not in relevant_ids] # Corrected syntax here
    idcg = 0.0
    for i, doc_id in enumerate(ideal_ids[:k], 1):
      rel = 1.0 if doc_id in relevant_ids else 0.0
      idcg += rel/(i+1)
    if idcg:
      return dcg/idcg
    return 0.0
  
# ------------------- Генерация ------------------------
class GenerateEvaluator:
  """Оценщик метрик генерации"""
  def __init__(
      self,
      llm_name: str = "nvidia/nemotron-3-super-120b-a12b:free",
      llm_api: str = "https://openrouter.ai/api/v1",
      api_key: str = "",
      metrics: List = None,
  ):
    self.api_key = os.getenv("OPENROUTER_API_KEY")
    self.llm = LangchainLLMWrapper(
        ChatOpenAI(
          base_url=llm_api,
          api_key=self.api_key,
          model=llm_name,
          temperature=0,
      )
    )
    langchain_embeddings = LangchainHuggingFaceEmbeddings(
      model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    self.embedding_model = LangchainEmbeddingsWrapper(langchain_embeddings)
    if metrics is None:
      self.metrics = [faithfulness, answer_relevancy]
    else:
      self.metrics = metrics

  def evaluate(
      self,
      state: RagState,
      ground_truth: str = None,
  ) -> GenerationMetrics:
    if state.retrieved_docs:
      retrieved_docs = [doc.data for doc in state.retrieved_docs]
    else:
      retrieved_docs=[]
    data = {
        "question": [state.query],
        "answer": [state.answer.text],
        "contexts": [retrieved_docs],
    }
    if ground_truth:
      data["ground_truth"] = [ground_truth]

    response = evaluate(
        dataset=Dataset.from_dict(data),
        metrics=self.metrics,
        llm=self.llm,
        embeddings=self.embedding_model
        
    )
    response = response.to_pandas()

    return GenerationMetrics(
        faithfulness = float(response["faithfulness"][0]) if "faithfulness" in response else None,
        context_recall = float(response["context_recall"][0]) if "context_recall" in response else None,
        context_precision = float(response["context_precision"][0]) if "context_precision" in response else None,
        answer_relevancy = float(response["answer_relevancy"][0]) if "answer_relevancy" in response else None,
        answer_correctness = float(response["answer_correctness"][0]) if "answer_correctness" in response else None,
        answer_similarity = float(response["answer_similarity"][0]) if "answer_similarity" in response else None,

    )

  def evaluate_batch(
      self,
      states: List[RagState],
      ground_truths: List[str] = None,
  ):
    queries = []
    answers = []
    contexts = []
    for state in states:
        if not state.answer:
            continue
        queries.append(state.query)
        answers.append(state.answer.text if hasattr(state.answer, 'text') else str(state.answer))
        if state.retrieved_docs:
            docs = [doc.data for doc in state.retrieved_docs]
            contexts.append(docs)
        else:
            contexts.append([])

    data = {
        "question": queries,
        "answer": answers,
        "contexts": contexts,
    }
    if ground_truths:
      data["ground_truth"] = ground_truths

    response = evaluate(
        dataset=Dataset.from_dict(data),
        metrics=self.metrics,
        llm=self.llm,
    )
    response = response.to_pandas()

    results = []
    for i in range(len(queries)):
        results.append(GenerationMetrics(
            faithfulness=float(response["faithfulness"][i]) if "faithfulness" in response else None,
            answer_relevancy=float(response["answer_relevancy"][i]) if "answer_relevancy" in response else None,
            context_precision=float(response["context_precision"][i]) if "context_precision" in response else None,
            context_recall=float(response["context_recall"][i]) if "context_recall" in response else None,
            answer_correctness=float(response["answer_correctness"][i]) if "answer_correctness" in response else None,
            answer_similarity=float(response["answer_similarity"][i]) if "answer_similarity" in response else None,
        ))

    return results
  
  def evaluate_no_context(
    self,
    states: List[RagState],
    ground_truths: List[str] = None,
):
    queries = []
    answers = []
    
    for state in states:
        if not state.answer:
            continue
        queries.append(state.query)
        answers.append(state.answer.text if hasattr(state.answer, 'text') else str(state.answer))
    
    if not queries:
        return []
    
    data = {
        "question": queries,
        "answer": answers,
    }
    if ground_truths:
        data["ground_truth"] = ground_truths[:len(queries)]
    
    metrics = []
    if ground_truths and any(ground_truths):
        metrics.append(answer_correctness)
        metrics.append(answer_similarity)
    
    response = evaluate(
        dataset=Dataset.from_dict(data),
        metrics=metrics,
        llm=self.llm,
        embeddings=self.embedding_model,
    )
    response = response.to_pandas()
    
    results = []
    for i in range(len(queries)):
        results.append(GenerationMetrics(
            faithfulness=None,
            answer_relevancy=float(response["answer_relevancy"][i]) if "answer_relevancy" in response else None,
            context_precision=None,
            context_recall=None,
            answer_correctness=float(response["answer_correctness"][i]) if "answer_correctness" in response else None,
            answer_similarity=float(response["answer_similarity"][i]) if "answer_similarity" in response else None,
        ))
    
    return results
