import sys
import argparse
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.embedder import Embedder
from src.vector_store import VectorStore
from src.retriever import retrieve, build_context
from src.llm import call_llm
from evaluation.qa_dataset import QA_DATASET
from evaluation.evaluator import RAGEvaluator

BASE_DIR = Path(__file__).parent.parent
VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"
RESULTS_PATH = Path(__file__).parent / "results.json"


def run_evaluation(num_questions: Optional[int] = None, human_eval: bool = False):

    print("\n[EVAL] Initializing RAG components...")
    embedder = Embedder()
    vector_store = VectorStore(persist_directory=str(VECTOR_STORE_DIR))
    evaluator = RAGEvaluator()

    if vector_store.is_empty():
        print("\n[ERROR] Vector store is empty!")
        print("  Please run the indexing step first:")
        print("  → python main.py")
        sys.exit(1)

    questions_to_eval = QA_DATASET[:num_questions] if num_questions else QA_DATASET

    print(f"\n[EVAL] Starting evaluation on {len(questions_to_eval)} questions...")
    print("=" * 65)

    all_results = []

    for i, qa in enumerate(questions_to_eval, start=1):
        print(f"\n[Q{qa['id']}/{len(questions_to_eval)}] {qa['question']}")
        print("-" * 60)

        # Step 1: Retrieve relevant chunks
        retrieved_chunks = retrieve(
            qa["question"], embedder, vector_store, top_k=3
        )

        # Step 2: Build context from chunks
        context = build_context(retrieved_chunks)

        # Step 3: Generate answer via LLM
        generated_answer = call_llm("", context, qa["question"])

        print(f"\n  Generated: {generated_answer[:120]}...")

        # Step 4: Run all evaluation metrics
        result = evaluator.evaluate_one(
            question=qa["question"],
            generated_answer=generated_answer,
            expected_answer=qa["expected_answer"],
            keywords=qa["keywords"],
            retrieved_chunks=retrieved_chunks,
            expected_source_doc=qa["source_doc"]
        )
        all_results.append(result)
        cos = result["cosine_similarity"]
        kw = result["keyword_overlap"]
        ret = result["retrieval_quality"]

        # Visual indicator: ✓ good (>0.6), ~ okay (>0.4), ✗ poor
        cos_icon = "✓" if cos > 0.6 else ("~" if cos > 0.4 else "✗")
        kw_icon = "✓" if kw["score"] > 0.6 else ("~" if kw["score"] > 0.4 else "✗")
        ret_icon = "✓" if ret["correct_retrieved"] else "✗"

        print(f"\n  {cos_icon} Cosine Similarity : {cos:.3f}")
        print(f"  {kw_icon} Keyword Overlap   : {kw['score']:.3f}  "
              f"(found: {kw['found']})")
        if kw["missing"]:
            print(f"     Missing keywords : {kw['missing']}")
        print(f"  {ret_icon} Correct Source   : {ret['correct_retrieved']}  "
              f"(retrieved: {ret['retrieved_sources']})")

        # Optional: Human evaluation rubric
        if human_eval:
            evaluator.print_human_eval_rubric(qa["question"], generated_answer)
            input("\nPress Enter to continue to the next question...")

    # Print summary table
    summary = evaluator.summarize_results(all_results)

    print("\n\n" + "=" * 65)
    print("  EVALUATION SUMMARY")
    print("=" * 65)
    print(f"  Total Questions Evaluated : {summary['total_questions']}")
    print(f"  Avg Cosine Similarity     : {summary['avg_cosine_similarity']:.3f}  "
          f"(target: >0.60)")
    print(f"  Avg Keyword Overlap       : {summary['avg_keyword_overlap']:.3f}  "
          f"(target: >0.60)")
    print(f"  Retrieval Accuracy        : {summary['retrieval_accuracy']:.3f}  "
          f"({summary['retrieval_accuracy_count']} correct)")
    print("=" * 65)

    # Interpretation guide
    print("\n  SCORE INTERPRETATION:")
    print("  Cosine Similarity  — 0.8+ excellent | 0.6+ good | 0.4+ fair | <0.4 poor")
    print("  Keyword Overlap    — 0.8+ excellent | 0.6+ good | 0.4+ fair | <0.4 poor")
    print("  Retrieval Accuracy — 0.9+ excellent | 0.7+ good | 0.5+ fair | <0.5 poor")

    evaluator.save_results(all_results, summary, str(RESULTS_PATH))

    print(f"\n  Full results saved to: {RESULTS_PATH}")
    print("\n[EVAL] Evaluation complete!\n")

    return summary, all_results


def print_detailed_result(result: dict):
    print(f"\nQuestion: {result['question']}")
    print(f"Generated: {result['generated_answer']}")
    print(f"Expected:  {result['expected_answer']}")
    print(f"Cosine Similarity: {result['cosine_similarity']}")
    print(f"Keyword Overlap:   {result['keyword_overlap']}")
    print(f"Retrieval Quality: {result['retrieval_quality']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the RAG system on the Q&A dataset"
    )
    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="Number of questions to evaluate (default: all 13)"
    )
    parser.add_argument(
        "--human",
        action="store_true",
        help="Show human evaluation rubric after each answer"
    )
    args = parser.parse_args()

    run_evaluation(num_questions=args.n, human_eval=args.human)
