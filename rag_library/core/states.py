import pandas as pd
from dataclasses import dataclass, field
from typing import List,Optional, Any, Dict

@dataclass
class RetrievedDocument:
  doc_id: int
  data: str
  score: float

@dataclass
class GeneratedAnswer:
  text: str
  token_num: int
  model_name: str

@dataclass
class RagState:
  # Инициализация начальных условий
  query: Optional[str] = None
  documents: Optional[List[str]] = None
  topk: int = 3

  # Эталонные данные для оценки
  relevant_ids: Optional[List[int]] = None
  ground_truth_answer: Optional[str] = None

  # Промежуточные результаты
  chunk_to_doc_map: Optional[List[int]] = None
  raw_documents: Optional[List[str]] = None
  raw_query: Optional[str] = None
  raw_chunks: Optional[List[str]] = None

  # Результаты
  retrieved_docs: Optional[List['RetrievedDocument']]= None
  answer: Optional[GeneratedAnswer]= None
  error: Optional[str] = None

  # Оценки
  search_metrics: Optional['RetrievalMetrics '] = None
  generation_metrics: Optional['GenerationMetric'] = None

@dataclass
class RetrievalMetrics:
  """Метрики поиска"""
  k_vals: List[int] = field(default_factory=lambda: [1, 3, 5])

  precision: Dict[int, float] = field(default_factory=dict)
  recall: Dict[int, float] = field(default_factory=dict)
  ndcg: Dict[int, float] = field(default_factory=dict)

  mrr: float = 0.0

  def get_precision(self, k: int) -> float:
    return self.precision.get(k, 0.0)

  def get_recall(self, k: int) -> float:
    return self.recall.get(k, 0.0)

  def to_dict(self) -> dict:
    result = {
        "MRR": round(self.mrr, 4),
    }
    for k in self.k_values:
        result[f"Precision@{k}"] = round(self.precision.get(k, 0.0), 4)
        result[f"Recall@{k}"] = round(self.recall.get(k, 0.0), 4)
        result[f"NDCG@{k}"] = round(self.ndcg.get(k, 0.0), 4)
    return result

  def __str__(self) -> str:
      parts = [f"MRR = {self.mrr:.3f}"]
      for k in self.k_vals:
          parts.append(f"Precision@{k} = {self.precision.get(k, 0):.3f}")
          parts.append(f"Recall@{k} = {self.recall.get(k, 0):.3f}")
      return ", ".join(parts)

@dataclass
class GenerationMetrics:
  faithfulness: float = None
  answer_relevancy: float = None
  context_precision: float = None
  context_recall: float = None
  answer_correctness: float = None
  answer_similarity: float = None

  aspect_critique: Dict[str, float] = field(default_factory=dict)

  def __str__(self) -> str:
    parts = [
        f"Faithfulness = {self.answer_relevancy:.3f}",
        f"AnswerRelevancy = {self.answer_relevancy:.3f}",
        f"AnswerCorrectness = {self.answer_correctness:.3f}",
        f"AnswerSimilarity = {self.answer_similarity:.3f}",
        f"ContextPrecision = {self.context_precision:.3f}",
        f"ContextRecall = {self.context_recall:.3f}",
    ]
    for metric, value in self.aspect_critique.items():
      parts.append(f"{metric} = {value:.3f}")
    return "; ".join(parts)

@dataclass
class ExperimentConfig:
  name: str = ""
  description: str=""
  preprocessing: Dict[str, bool] = field(default_factory=dict)
  chunking: Dict[str, Any] = field(default_factory=dict)
  retrieval: Dict[str, Any] = field(default_factory=dict)
  generation: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ExperimentRun:
  name: str
  config: ExperimentConfig
  df_metrics: pd.DataFrame
  description: str = ""
  retrieval_metrics: Dict[str, float] = field(default_factory=dict)
  generation_metrics: Dict[str, float] = field(default_factory=dict)
  error: str = None

