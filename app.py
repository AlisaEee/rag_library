import streamlit as st
import json
import os
import sys
from typing import List, Dict, Any
from pathlib import Path

sys.path.append(os.path.dirname(__file__))

from rag_library.core.pipeline import RagPipeline
from rag_library.search_strategies import DenseRetrievalStrategy, SparseRetrievalStrategy, HybridRetrievalStrategy, MultiVectorRetrievalStrategy, RerankerStrategy
from rag_library.core.stages import ChunkingStage, PreprocessingStage, RetrievalStage, GenerationStage
from rag_library.chunkers import FixSizeChunker, SemanticChunker, ParagraphChunker, SentenceChunker
from rag_library.preprocess import Lowercaser, StopWordsRemover, Lemmatizator, PunctuationRemover

st.set_page_config(page_title="Система построения RAG", layout="wide")


def get_default_config() -> str:
    return json.dumps({
        "name": "Базовая конфигурация",
        "topk": 2,
        "preprocessing": {
            "lowercase": True,
            "stopwords": False,
            "punctuation": False,
            "lemmatization": False
        },
        "chunking": {
            "type": "fix_size",
            "size": 30,
            "intersection_len": 3
        },
        "retrieval": {
            "strategy": "dense",
            "strategy_params": {}
        },
        "generation": {
            "model": "nvidia/nemotron-3-super-120b-a12b:free",
            "temperature": 0.7,
            "max_tokens": 512,
            "top_p": 0.9
        }
    }, indent=2, ensure_ascii=False)


def build(config: Dict[str, Any], documents: List[str]) -> RagPipeline:
    stages = []
    chunking_config = config.get("chunking")
    if chunking_config:
        chunker_type = chunking_config.get("type", "fix_size")
        
        if chunker_type == "fix_size":
            chunker = FixSizeChunker(
                size=chunking_config.get("size", 20),
                intersection_len=chunking_config.get("intersection_len", 3)
            )
        elif chunker_type == "sentence":
            chunker = SentenceChunker()
        elif chunker_type == "paragraph":
            chunker = ParagraphChunker()
        elif chunker_type == "semantic":
            chunker = SemanticChunker(
                threshold=chunking_config.get("threshold", 0.75),
                model_name=chunking_config.get("model_name", "intfloat/multilingual-e5-large")
            )
        else:
            st.warning(f"Неизвестная стратегия сегментации, применяем разбиение фиксированного размера")
            chunker = FixSizeChunker()
        
        stages.append(ChunkingStage(chunker))

    preprocessing_config = config.get("preprocessing")
    if preprocessing_config:
        processors = []
        
        if preprocessing_config.get("lowercase"):
            processors.append(Lowercaser())
        if preprocessing_config.get("stopwords"):
            processors.append(StopWordsRemover())
        if preprocessing_config.get("punctuation"):
            processors.append(PunctuationRemover())
        if preprocessing_config.get("lemmatization"):
            processors.append(Lemmatizator())
        
        if processors:
            stages.append(PreprocessingStage(processors, process_query=True))
    
    retrieval_config = config.get("retrieval", {})
    strategy = retrieval_config.get("strategy", "dense")
    strategy_params = retrieval_config.get("strategy_params", {})
    if retrieval_config:
        if strategy == "dense":
            retrieval_stage = RetrievalStage(strategy_type="dense")
            retrieval_stage.strategy = DenseRetrievalStrategy()
        elif strategy == "sparse":
            retrieval_stage = RetrievalStage(strategy_type="sparse")
            retrieval_stage.strategy = SparseRetrievalStrategy()
        elif strategy == "hybrid":
            retrieval_stage = RetrievalStage(strategy_type="hybrid")
            retrieval_stage.strategy = HybridRetrievalStrategy(**strategy_params)
        elif strategy == "multivector":
            retrieval_stage = RetrievalStage(strategy_type="multivector")
            retrieval_stage.strategy = MultiVectorRetrievalStrategy()
        elif strategy == "rerank":
            base_strategy_name = strategy_params.get("base_strategy", "dense")
            base_strategy_params = strategy_params.get("base_strategy_params", {})
            topk_rerank = strategy_params.get("topk_rerank", 3)

            retrieval_stage = RetrievalStage(strategy_type="rerank")
            retrieval_stage.strategy = RerankerStrategy(
                base_strategy=base_strategy_name,
                topk_rerank=topk_rerank,
                **base_strategy_params 
            )
        else:
            st.warning(f"Неизвестная стратегия извлечения, применяем плотные вектора")
            retrieval_stage = RetrievalStage(strategy_type="dense")
        
        stages.append(retrieval_stage)

    generation_config = config.get("generation")
    if generation_config:
        stages.append(GenerationStage(
            model_name=generation_config.get("model", "nvidia/nemotron-3-super-120b-a12b:free"),
            temperature=generation_config.get("temperature", 0.7),
            max_tokens=generation_config.get("max_tokens", 512),
            top_p=generation_config.get("top_p", 0.9),
        ))
    
    return RagPipeline(
        name=config.get("name", "Pipeline"),
        stages=stages,
        documents=documents,
        topk=config.get("topk", 3)
    )


def main():
    st.markdown('<h1 style="text-align: center;">Система построения RAG</h1>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Документы")
        
        upload_option = st.radio("Способ загрузки:", ["Текстовое поле", "Загрузить файлы"])
        
        documents = []
        
        if upload_option == "Текстовое поле":
            doc_text = st.text_area(
                "Введите текст:",
                height=200,
            )
            if doc_text:
                documents = [doc_text]
        else:
            uploaded_files = st.file_uploader(
                "Загрузите текстовые файлы",
                type=['txt', 'md'],
                accept_multiple_files=True
            )
            if uploaded_files:
                for file in uploaded_files:
                    content = file.read().decode('utf-8')
                    documents.append(content)
        
        if documents:
            st.success(f"Загружено документов: {len(documents)}")
            
        
        st.subheader("Конфигурация пайплайна")
        
        config_json = st.text_area(
            "JSON конфигурация:",
            value=get_default_config(),
            height=500
        )
        
        try:
            pipeline_config = json.loads(config_json)
            st.success("Конфигурация валидна")
        except json.JSONDecodeError as e:
            st.error(f"Ошибка JSON: {e}")
            pipeline_config = None
    
    with col2:
        st.subheader("Тестирование")
        
        if documents and pipeline_config:
            try:
                pipeline = build(pipeline_config, documents)
                
                query = st.text_input("Введите вопрос:", placeholder="Что такое искусственный интеллект?")
                
                if st.button("Запустить", type="primary", use_container_width=True):
                    if not query:
                        st.warning("Введите вопрос")
                    else:
                        with st.spinner("Обработка..."):
                            result = pipeline.run(query)
                        
                        st.markdown("### Результаты")
                        
                        if result.retrieved_docs:
                            st.markdown("#### Найденные документы:")
                            for i, doc in enumerate(result.retrieved_docs):
                                with st.container():
                                    st.markdown(f"""
                                    <div style="background-color: white; padding: 0.8rem; border-radius: 0.5rem; margin-bottom: 0.5rem; border-left: 4px solid #2E86AB;">
                                        <b>Документ {i+1}</b> (Оценка: {doc.score:.4f})<br>
                                        {doc.data[:200]}{'...' if len(doc.data) > 200 else ''}
                                    </div>
                                    """, unsafe_allow_html=True)
                        else:
                            st.info("Документы не найдены")
                        
                        if result.answer:
                            st.markdown("#### Сгенерированный ответ:")
                            st.markdown(f"""
                            <div style="background-color: #d4edda; padding: 1rem; border-radius: 0.5rem; margin-top: 1rem;">
                                {result.answer.text}
                            </div>
                            """, unsafe_allow_html=True)
                        
                        if result.error:
                            st.error(f"Ошибка: {result.error}")
            except Exception as e:
                st.error(f"Ошибка: {e}")
        else:
            if not documents:
                st.info("Загрузите документы для начала работы")
            elif not pipeline_config:
                st.info("Настройте конфигурацию JSON")


if __name__ == "__main__":
    main()