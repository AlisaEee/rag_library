from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer
from typing import List
from rag_library.core.provider import Chunker

class FixSizeChunker(Chunker):
  """Разбиение на чанки фиксированного размера с пересечением"""
  def __init__(self, size: int = 7, intersection_len: int = 3):
    self.size = size
    self.intersection_len = intersection_len
 
  def chunk(self, text: str) -> List[str]:
    words = text.split()
    if len(words) <= self.size:
        return [text]

    all_chunks = []
    step = self.size - self.intersection_len
    for i in range(0, len(words), step):
        chunk = words[i:i + self.size]
        all_chunks.append(' '.join(chunk))
    return all_chunks

class SentenceChunker(Chunker):
  """Разбиение на предложения"""
  def __init__(self):
    pass

  def chunk(self, text: str) -> List[str]:
    sentences = sent_tokenize(text, language='russian')
    return sentences if sentences else [text]

class ParagraphChunker(Chunker):
  """Разбиение по абзацам"""
  def __init__(self):
    pass

  def chunk(self, text: str) -> List[str]:
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    return paragraphs if paragraphs else [text]


class SemanticChunker(Chunker):
  """Семантическое разбиение на основе эмбеддингов"""

  def __init__(self, threshold: float = 0.75, model_name: str = 'intfloat/multilingual-e5-large', max_chunk_size: int = 500):
    self.threshold = threshold
    self.model_name = model_name
    self.model = None
    self.max_chunk_size = max_chunk_size

  def _load_model(self):
    if self.model is None:
      self.model = SentenceTransformer(self.model_name)

  def chunk(self, text: str) -> List[str]:
    sentences = sent_tokenize(text, language='russian')
    if len(sentences) <= 1:
      return [text]

    self._load_model()
    embeddings = self.model.encode(sentences, normalize_embeddings=True)

    semantic_chunks = []
    current_chunk = sentences[0]

    for i in range(1, len(sentences)):
      similarity = embeddings[i-1] @ embeddings[i]
      if similarity > self.threshold and (current_chunk + " " + sentences[i]) <= self.max_chunk_size:
        current_chunk += " " + sentences[i]
      else:
        semantic_chunks.append(current_chunk)
        current_chunk = sentences[i]

    semantic_chunks.append(current_chunk)
    return semantic_chunks
