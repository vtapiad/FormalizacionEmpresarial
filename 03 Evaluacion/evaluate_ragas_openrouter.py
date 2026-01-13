# evaluate_ragas_openrouter.py
import os

# Mitigación típica de conflicto de runtimes OpenMP/DLL en Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# Fuerza a que torch cargue primero sus DLLs (antes de datasets/langchain/ragas/etc.)
import torch  # noqa: F401


def parse_pnte_jsonl(file_path: str):
    """Extrae preguntas y ground_truth desde tu JSONL."""
    import json
    import re

    questions = []
    ground_truths = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line)
                text = data.get("text", "")

                q_match = re.search(r"Pregunta:\n(.*?)\n\[/INST\]", text, re.DOTALL)
                gt_match = re.search(r"\[/INST\]\n(.*?)\n</s>", text, re.DOTALL)

                if q_match and gt_match:
                    questions.append(q_match.group(1).strip())
                    ground_truths.append(gt_match.group(1).strip())
            except Exception:
                continue

    return questions, ground_truths


def _build_run_config():
    """Reduce concurrencia y aumenta reintentos/timeout para minimizar 500/timeouts."""
    try:
        from ragas.run_config import RunConfig  # type: ignore

        return RunConfig(max_workers=1, timeout=240, max_retries=10)
    except Exception:
        return None


def _build_judge_llm_chatopenai():
    """
    Juez OpenRouter con ChatOpenAI (blindado).
    - NO usa OPENAI_API_KEY como fallback (evita que se vaya a OpenAI por error).
    - Fuerza base_url OpenRouter.
    - Setea OPENAI_API_KEY y OPENAI_BASE_URL para compatibilidad con SDKs OpenAI-compatible.
    """
    import os
    from langchain_openai import ChatOpenAI

    model = os.getenv("RAGAS_JUDGE_MODEL")
    if not model:
        raise ValueError("RAGAS_JUDGE_MODEL no está definido en el .env")

    # SIEMPRE usar OpenRouter
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("No se encontró OPENROUTER_API_KEY en el entorno.")

    base_url = os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1"

    # Blindaje: muchas libs leen variables OPENAI_* aunque uses base_url custom
    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["OPENAI_BASE_URL"] = base_url

    kwargs = dict(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0.0,
        max_retries=10,
    )

    try:
        return ChatOpenAI(**kwargs, timeout=240)
    except TypeError:
        return ChatOpenAI(**kwargs, request_timeout=240)


def _pick_compatible_metrics():
    """
    Selecciona métricas del namespace clásico `ragas.metrics` (compatibles con evaluate() en tu instalación).
    Elegimos un set más “justo” para contexto largo:
      - faithfulness: grounding
      - context_recall: si el contexto contiene lo necesario
      - context_precision: (opcional) tiende a castigar chunks largos, pero útil para ver ruido
      - semantic_similarity: compara respuesta vs ground_truth de forma semántica (si está disponible)
      - answer_correctness / factual_correctness: si existen en tu versión clásica
    """
    from ragas import metrics as m

    selected = []

    def add_if_exists(attr_name: str):
        if hasattr(m, attr_name):
            selected.append(getattr(m, attr_name))

    # Base (casi siempre existen)
    add_if_exists("faithfulness")
    add_if_exists("context_recall")

    # Útiles, pero pueden no existir según versión
    add_if_exists("semantic_similarity")
    add_if_exists("answer_correctness")
    add_if_exists("factual_correctness")
    add_if_exists("context_relevancy")
    add_if_exists("context_relevance")
    add_if_exists("context_precision")

    # Asegura mínimo 2 métricas
    if len(selected) < 2:
        selected = []
        add_if_exists("faithfulness")
        add_if_exists("context_precision")

    if not selected:
        raise RuntimeError(
            "No pude encontrar métricas compatibles en ragas.metrics. "
            "Revisa tu versión de ragas o pégame `python -c \"import ragas; print(ragas.__version__)\"`."
        )

    # Elimina duplicados por nombre
    uniq = []
    seen = set()
    for met in selected:
        name = getattr(met, "name", None) or getattr(met, "__name__", str(met))
        if name not in seen:
            uniq.append(met)
            seen.add(name)

    return uniq


def _sanitize_cell(x):
    """Asegura una sola línea por celda en el CSV."""
    if not isinstance(x, str):
        return x
    return x.replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n")


def run_evaluation():
    import csv
    from tqdm import tqdm
    from dotenv import load_dotenv
    from datasets import Dataset
    from ragas import evaluate

    # Tu RAG (LangChain) independiente del juez
    from app import rag_chain

    load_dotenv()

    judge_llm = _build_judge_llm_chatopenai()
    run_config = _build_run_config()
    metrics = _pick_compatible_metrics()

    print("--- Métricas seleccionadas ---")
    for met in metrics:
        print(" -", getattr(met, "name", None) or getattr(met, "__name__", str(met)))

    eval_file = os.getenv("EVAL_FILE_PATH")
    if not eval_file or not os.path.exists(eval_file):
        raise FileNotFoundError(
            f"EVAL_FILE_PATH no existe o no fue definido. Valor: {eval_file}"
        )

    questions, ground_truths = parse_pnte_jsonl(eval_file)
    if not questions:
        raise ValueError("No se encontraron preguntas válidas en el JSONL.")

    # Permite evaluar menos filas si deseas (ej. EVAL_LIMIT=10)
    limit = os.getenv("EVAL_LIMIT")
    if limit:
        try:
            n = int(limit)
            questions = questions[:n]
            ground_truths = ground_truths[:n]
        except Exception:
            pass

    results = {"question": [], "answer": [], "contexts": [], "ground_truth": []}

    print(f"--- Generando respuestas con {os.getenv('LLM_MODEL')} ---")
    for i in tqdm(range(len(questions))):
        q = questions[i]
        response = rag_chain.invoke({"input": q})

        results["question"].append(q)
        results["answer"].append(response.get("answer", ""))

        ctx_docs = response.get("context", []) or []
        results["contexts"].append([doc.page_content for doc in ctx_docs])

        results["ground_truth"].append(ground_truths[i])

    dataset = Dataset.from_dict(results)

    print(f"--- Evaluando con Juez: {os.getenv('RAGAS_JUDGE_MODEL')} ---")
    if run_config is not None:
        score = evaluate(dataset, metrics=metrics, llm=judge_llm, run_config=run_config)
    else:
        score = evaluate(dataset, metrics=metrics, llm=judge_llm)

    df = score.to_pandas().applymap(_sanitize_cell)
    df.to_csv(
        "reporte_evaluacion_pnte.csv",
        index=False,
        sep="|",
        encoding="utf-8",
        quoting=csv.QUOTE_ALL,
        lineterminator="\n",
    )

    print("Evaluación exitosa. CSV: reporte_evaluacion_pnte.csv")
    print("\nResumen:")
    print(score)


if __name__ == "__main__":
    run_evaluation()
