from pathlib import Path
import os
import json
import re
from openai import OpenAI
import pandas as pd
from datetime import datetime
from typing import List, Any, Tuple, Optional
from rag_library.core.states import ExperimentConfig, RagState, ExperimentRun
from rag_library.logger import logger
from rag_library.core.pipeline import RagPipeline
from rag_library.core.stages import ChunkingStage, PreprocessingStage, RetrievalEvaluationStage, RetrievalStage, GenerationEvaluateStage, GenerationStage
from rag_library.chunkers import FixSizeChunker, SemanticChunker, ParagraphChunker, SentenceChunker
from rag_library.preprocess import Lowercaser, StopWordsRemover, Lemmatizator,PunctuationRemover
from ragas.metrics import faithfulness,answer_correctness, answer_similarity, answer_relevancy, context_precision, context_recall

class ExperimentRunner:
  """Исполнитель эксперимента"""

  def __init__(self, path: str = "./experiments"):
    self.path = Path(path)
    self.path.mkdir(exist_ok=True)

  def _build_pipeline(
      self,
      config: ExperimentConfig,
      documents: List[str],
      ground_truth_answers: List[str] = None
  ) -> RagPipeline:

    stages = []
    if config.chunking:
        chunker_type = config.chunking.get("type", "fix_size")
        chunker_params = config.chunking.get("params", {})
        
        if chunker_type == "fix_size":
            chunker = FixSizeChunker(
                size=chunker_params.get("size", 7),
                intersection_len=chunker_params.get("intersection_len", 3)
            )
        elif chunker_type == "sentence":
            chunker = SentenceChunker()
        elif chunker_type == "paragraph":
            chunker = ParagraphChunker()
        elif chunker_type == "semantic":
            chunker = SemanticChunker(
                threshold=chunker_params.get("threshold", 0.75),
                model_name=chunker_params.get("model_name", "intfloat/multilingual-e5-large")
            )
        else:
            raise ValueError(f"Неизвестный тип чанкера: {chunker_type}")
        
        stages.append(ChunkingStage(chunker))
    if config.preprocessing:
        processors = []
        if config.preprocessing.get("lowercase"):
            processors.append(Lowercaser())
        if config.preprocessing.get("stopwords"):
            processors.append(StopWordsRemover())
        if config.preprocessing.get("punctuation"):
            processors.append(PunctuationRemover())
        if config.preprocessing.get("lemmatization"):
            processors.append(Lemmatizator())
        if processors:
            stages.append(PreprocessingStage(processors, process_query=False))

    if config.retrieval:
        strategy_type = config.retrieval.get("strategy", "dense")
        strategy_params = config.retrieval.get("strategy_params", {})
        
        stages.append(RetrievalStage(
            strategy_type=strategy_type,
            strategy_params=strategy_params
        ))

    if config.generation:
        stages.append(GenerationStage(
            model_name=config.generation.get("model", "nvidia/nemotron-3-super-120b-a12b:free"),
            temperature=config.generation.get("temperature", 0.7),
            max_tokens=config.generation.get("max_tokens", 512),
        ))

    if config.retrieval:
      stages.append(RetrievalEvaluationStage(k_vals=[1, 3]))

    if config.generation:
      if ground_truth_answers:
          metrics = [faithfulness, answer_correctness]
      else:
          metrics = [faithfulness]
      stages.append(GenerationEvaluateStage(
          metrics=metrics,
      ))

    return RagPipeline(
        name=config.name,
        stages=stages,
        documents=documents,
        topk=config.retrieval.get("topk", 3) if config.retrieval else 3
    )

  def _run_config(
      self,
      run_name: str,
      run_description: str,
      config: ExperimentConfig,
      documents: List[str],
      test_queries: List[str],
      exp_dir: Path,
      ground_truth_ids: List[List[int]] = None,
      ground_truth_answers: List[int] = None,
  ) -> ExperimentRun:

      logger.info(f"\nЗапуск: {run_name}")
      logger.info(f"Описание запуска: {run_description}")

      run_dir = exp_dir / run_name
      run_dir.mkdir(exist_ok=True)

      log_file = run_dir / "pipeline.log"
      file_logger_id = logger.add(log_file, level="INFO", format="{time:HH:mm:ss} | {level: <8} | {message}")

      try:
        pipeline = self._build_pipeline(
            config=config,
            documents=documents,
            ground_truth_answers=ground_truth_answers,
        )

        states = []
        for i, query in enumerate(test_queries):
            state = RagState(
                query=query,
                documents=documents,
                topk=config.retrieval.get("topk", 3) if config.retrieval else 3
            )
            if ground_truth_ids:
                state.relevant_ids = ground_truth_ids[i]
            if ground_truth_answers and i < len(ground_truth_answers):
                state.ground_truth_answer = str(ground_truth_answers[i])
            states.append(state)

        results = pipeline.run_states(states)

        retrieval_metrics = {}
        generation_metrics = {}

        for state in results:
            if hasattr(state, 'search_metrics') and state.search_metrics:
                if not retrieval_metrics:
                    retrieval_metrics = {}
                if hasattr(state.search_metrics, 'mrr') and state.search_metrics.mrr is not None:
                    retrieval_metrics.setdefault("mrr", []).append(state.search_metrics.mrr)

                if hasattr(state.search_metrics, 'precision') and state.search_metrics.precision:
                    for k, v in state.search_metrics.precision.items():
                        retrieval_metrics.setdefault(f"precision@{k}", []).append(v)

                if hasattr(state.search_metrics, 'recall') and state.search_metrics.recall:
                    for k, v in state.search_metrics.recall.items():
                        retrieval_metrics.setdefault(f"recall@{k}", []).append(v)

                if hasattr(state.search_metrics, 'ndcg') and state.search_metrics.ndcg:
                    for k, v in state.search_metrics.ndcg.items():
                        retrieval_metrics.setdefault(f"ndcg@{k}", []).append(v)

            if hasattr(state, 'generation_metrics') and state.generation_metrics:
                if not generation_metrics:
                    generation_metrics = {}
                for field_name in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall', 'answer_correctness', 'answer_similarity']:
                    value = getattr(state.generation_metrics, field_name, None)
                    if value is not None:
                        generation_metrics.setdefault(field_name, []).append(value)
                if hasattr(state.generation_metrics, 'aspect_critique') and state.generation_metrics.aspect_critique:
                    for name, value in state.generation_metrics.aspect_critique.items():
                        generation_metrics.setdefault(f"aspect_{name}", []).append(value)
        avg_retrieval = {}
        for metric, values in retrieval_metrics.items():
            avg_retrieval[f"avg_{metric}"] = sum(values) / len(values)

        avg_generation = {}
        for metric, values in generation_metrics.items():
            avg_generation[f"avg_{metric}"] = sum(values) / len(values)


        detailed_rows = []
        for i, state in enumerate(results):
            row = {
                "№": i + 1,
                "Запрос": state.query,
                "Сгенерированный ответ": state.answer.text if state.answer else None,
                "Количество найденных чанков": len(state.retrieved_docs) if state.retrieved_docs else 0,
            }
                    
            if state.retrieved_docs:
                chunks_text = []
                chunks_indices = []
                for doc in state.retrieved_docs:
                    chunks_text.append(f"[{doc.doc_id}] {doc.data[:200]}..." if len(doc.data) > 200 else f"[{doc.doc_id}] {doc.data}")
                    chunks_indices.append(doc.doc_id)
                row["Найденные чанки (с ID)"] = "\n---\n".join(chunks_text)
                row["ID найденных чанков"] = ", ".join(map(str, chunks_indices))
            else:
                row["Найденные чанки (с ID)"] = ""
                row["ID найденных чанков"] = ""
    
            if ground_truth_ids and i < len(ground_truth_ids):
                row["Эталонные ID документов"] = str(ground_truth_ids[i])
                
                if state.retrieved_docs:
                    found_ids = [doc.doc_id for doc in state.retrieved_docs]
                    expected_ids = ground_truth_ids[i]
                    intersection = set(found_ids) & set(expected_ids)
                    row["Совпадение ID"] = f"{len(intersection)} / {len(expected_ids)} = {len(intersection)/len(expected_ids)*100:.1f}%" if expected_ids else "0%"
                    row["Найдены релевантные"] = ", ".join(map(str, intersection)) if intersection else "Нет"
                else:
                    row["Совпадение ID"] = "0 / 0 = 0%"
                    row["Найдены релевантные"] = "Нет"
            else:
                row["Эталонные ID документов"] = ""
                row["Совпадение ID"] = ""
                row["Найдены релевантные"] = ""
    
            if hasattr(state, 'search_metrics') and state.search_metrics:
                row["MRR"] = state.search_metrics.mrr if state.search_metrics.mrr is not None else ""
                for k, v in state.search_metrics.precision.items():
                    row[f"Precision@{k}"] = v
                for k, v in state.search_metrics.recall.items():
                    row[f"Recall@{k}"] = v
                for k, v in state.search_metrics.ndcg.items():
                    row[f"NDCG@{k}"] = v
            else:
                row["MRR"] = ""
                for k in [1, 3, 5]:
                    row[f"Precision@{k}"] = ""
                    row[f"Recall@{k}"] = ""
                    row[f"NDCG@{k}"] = ""
    
            if hasattr(state, 'generation_metrics') and state.generation_metrics:
                row["Faithfulness"] = state.generation_metrics.faithfulness if state.generation_metrics.faithfulness is not None else ""
                row["Answer Relevancy"] = state.generation_metrics.answer_relevancy if state.generation_metrics.answer_relevancy is not None else ""
                row["Context Precision"] = state.generation_metrics.context_precision if state.generation_metrics.context_precision is not None else ""
                row["Context Recall"] = state.generation_metrics.context_recall if state.generation_metrics.context_recall is not None else ""
                row["Answer Correctness"] = state.generation_metrics.answer_correctness if state.generation_metrics.answer_correctness is not None else ""
                row["Answer Similarity"] = state.generation_metrics.answer_similarity if state.generation_metrics.answer_similarity is not None else ""
            else:
                row["Faithfulness"] = ""
                row["Answer Relevancy"] = ""
                row["Context Precision"] = ""
                row["Context Recall"] = ""
                row["Answer Correctness"] = ""
                row["Answer Similarity"] = ""
    
            detailed_rows.append(row)
        detailed_df = pd.DataFrame(detailed_rows)
        detailed_df.to_excel(run_dir / "detailed_results.xlsx", index=False)

        logger.success(f"Успешно завершено")

        return ExperimentRun(
            name=run_name,
            description=run_description,
            config=config,
            retrieval_metrics=avg_retrieval,
            generation_metrics=avg_generation,
            df_metrics=detailed_df,
        )

      except Exception as e:
          logger.error(f"Ошибка: {e}")
          return ExperimentRun(
              name=run_name,
              description=run_description,
              config=config,
              error=str(e),
          )
      finally:
          logger.remove(file_logger_id)


  def _generate_report(
    self,
    experiment_name: str,
    experiment_description: str,
    runs: List[ExperimentRun],
    exp_dir: Path,
) -> None:

    md = f"""# {experiment_name}

        **Дата:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

        **Описание:** {experiment_description}

        ---

        ## Сравнение конфигураций

        | Конфигурация | Описание | MRR | Faithfulness | Precision@3 | Recall@3 |
        |--------------|----------|-----|--------------|-------------|----------|
        """

    for run in runs:
        if run.error:
            md += f"| {run.name} | {run.description} | Ошибка | Ошибка | Ошибка | Ошибка |\n"
        else:
            mrr = run.retrieval_metrics.get('avg_mrr', '-')
            faith = run.generation_metrics.get('avg_faithfulness', '-')
            p3 = run.retrieval_metrics.get('avg_precision@3', '-')
            r3 = run.retrieval_metrics.get('avg_recall@3', '-')

            mrr_str = f"{mrr:.3f}" if isinstance(mrr, float) else "-"
            faith_str = f"{faith:.3f}" if isinstance(faith, float) else "-"
            p3_str = f"{p3:.3f}" if isinstance(p3, float) else "-"
            r3_str = f"{r3:.3f}" if isinstance(r3, float) else "-"

            md += f"| {run.name} | {run.description} | {mrr_str} | {faith_str} | {p3_str} | {r3_str} |\n"

    md += "\n---\n\n## Детальные метрики\n\n"

    for run in runs:
        if run.error:
            md += f"### {run.name} - ОШИБКА\n\n{run.error}\n\n---\n\n"
            continue

        md += f"### {run.name}\n\n"
        md += f"**Описание:** {run.description}\n\n"

        if run.retrieval_metrics:
            md += "#### Метрики поиска\n"
            md += "| Метрика | Значение |\n"
            md += "|---------|----------|\n"
            for k, v in run.retrieval_metrics.items():
                if isinstance(v, float):
                    md += f"| {k} | {v:.4f} |\n"
                else:
                    md += f"| {k} | {v} |\n"
            md += "\n"

        if run.generation_metrics:
            md += "#### Метрики генерации\n"
            md += "| Метрика | Значение |\n"
            md += "|---------|----------|\n"
            for k, v in run.generation_metrics.items():
                if isinstance(v, float):
                    md += f"| {k} | {v:.4f} |\n"
                else:
                    md += f"| {k} | {v} |\n"
            md += "\n"

        md += f"**Файлы:** detailed_results.xlsx, pipeline.log\n\n"
        md += "---\n\n"

    with open(exp_dir / "report.md", "w", encoding="utf-8") as f:
        f.write(md)

    logger.info(f"Report saved: {exp_dir / 'report.md'}")

  def _generate_questions_from_documents(
        self,
        documents: List[str],
        questions_per_doc: int = 1,
        model_name: str = "nvidia/nemotron-3-super-120b-a12b:free",
    ) -> Tuple[List[str], List[str], List[List[int]]]:
        
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )
        
        all_queries = []
        all_answers = []
        all_doc_ids = []
        
        for doc_idx, doc in enumerate(documents):
            prompt = f"""Сгенерируй {questions_per_doc} вопросов по тексту. Каждый вопрос должен быть на понимание текста.
            Формат: вопрос -> ответ

            Текст: {doc[:1500]}

            Ответь в формате:
            Q: вопрос 1
            A: ответ 1
            Q: вопрос 2
            A: ответ 2"""
                    
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    max_tokens=400,
                )
                
                content = response.choices[0].message.content
                q_pattern = r'Q:\s*(.+?)(?=\nA:|$)'
                a_pattern = r'A:\s*(.+?)(?=\nQ:|$)'
                
                questions = re.findall(q_pattern, content, re.DOTALL)
                answers = re.findall(a_pattern, content, re.DOTALL)
                
                for q, a in zip(questions[:questions_per_doc], answers[:questions_per_doc]):
                    if q and a:
                        all_queries.append(q.strip())
                        all_answers.append(a.strip())
                        all_doc_ids.append([doc_idx])
                        
            except Exception as e:
                logger.error(f"Ошибка: {e}")
        
        return all_queries, all_answers, all_doc_ids
    
  def run_experiment(
        self,
        name: str,
        description: str,
        runs_configs: List[ExperimentConfig],
        documents: List[str],
        test_queries: Optional[List[str]] = None,
        ground_truth_ids: List[List[int]] = None,
        ground_truth_answers: List[str] = None,
        auto_generate_questions: bool = True,
        questions_per_doc: int = 1,
    ) -> List[ExperimentRun]:
        
        if auto_generate_questions and not test_queries:
            logger.info("Генерация тестовых вопросов из документов...")
            test_queries, ground_truth_answers, ground_truth_ids = self._generate_questions_from_documents(
                documents, questions_per_doc
            )
        if not test_queries:
            logger.error("Нет тестовых запросов. Эксперимент отменён.")
            return []

        exp_dir = self.path / name.replace(" ", "_")
        exp_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"ЭКСПЕРИМЕНТ: {name}")
        logger.info(f"Описание: {description}")
        logger.info(f"Конфигураций: {len(runs_configs)}")

        runs_results = []

        for config in runs_configs:
            result = self._run_config(
                run_name=config.name,
                run_description=config.description,
                config=config,
                documents=documents,
                test_queries=test_queries,
                exp_dir=exp_dir,
                ground_truth_ids=ground_truth_ids,
                ground_truth_answers=ground_truth_answers,
            )
            runs_results.append(result)

        self._generate_report(name, description, runs_results, exp_dir)
        
        with open(exp_dir / "experiment.json", "w", encoding="utf-8") as f:
            json.dump({
                "name": name,
                "description": description,
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "runs": [
                    {
                        "name": r.name,
                        "description": r.description,
                        "config": {
                            "preprocessing": r.config.preprocessing if r.config else None,
                            "chunking": r.config.chunking if r.config else None,
                            "retrieval": r.config.retrieval if r.config else None,
                            "generation": r.config.generation if r.config else None,
                        },
                        "retrieval_metrics": r.retrieval_metrics,
                        "generation_metrics": r.generation_metrics,
                        "error": r.error,
                    }
                    for r in runs_results
                ]
            }, f, ensure_ascii=False, indent=2)
        
        return runs_results
