import re
from rag_library.core.provider import TextProcessor
import nltk
from nltk.tokenize import word_tokenize
import spacy
nlp = spacy.load('ru_core_news_sm')
nltk.download('stopwords')
ru_stopwords = nltk.corpus.stopwords.words('russian')

class PunctuationRemover(TextProcessor):
  """Удаление пунктурации"""
  def process(self, text: str):
      punctuation = [re.escape(char) for char in ['.', ',', '"', '!', '?', '(', ')', ':', ';', '_', '/']]
      document = re.sub('|'.join(punctuation), ' ', text)
      document = ' '.join(document.split())
      return document

class Lemmatizator(TextProcessor):
  """Лемматизация"""
  def process(self, text: str):
    document_lower = text.lower()
    words = word_tokenize(document_lower, language='russian')
    doc = nlp(" ".join(words))
    lemmas = [token.lemma_ for token in doc]
    document = " ".join(lemmas)
    return document

class StopWordsRemover(TextProcessor):
  """Удаление стоп-слов"""
  def process(self, text: str):
    document = [word for word in text.split() if word.lower() not in ru_stopwords]
    document = ' '.join(document)
    return document

class Lowercaser(TextProcessor):
  """Приведение к нижнему регистру"""
  def process(self, text: str):
    return text.lower()