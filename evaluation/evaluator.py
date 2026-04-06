import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from datetime import datetime


class RAGEvaluator:

    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2"):
        print("[EVAL] Loading evaluation embedding model...")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        print("[EVAL] Evaluator ready.")

    # METRIC 1: Cosine Similarity
    def cosine_similarity_score(
        self,
        generated_answer: str,
        expected_answer: str
    ) -> float:

        embeddings = self.embedding_model.encode([generated_answer, expected_answer])

        score = cosine_similarity(
            embeddings[0].reshape(1, -1),
            embeddings[1].reshape(1, -1)
        )[0][0]

        return round(float(score), 4)

    # METRIC 2: Keyword Overlap
    def keyword_overlap_score(
        self,
        generated_answer: str,
        keywords: list[str]
    ) -> dict:

        answer_lower = generated_answer.lower()

        found = []
        missing = []

        for kw in keywords:
            if kw.lower() in answer_lower:
                found.append(kw)
            else:
                missing.append(kw)

        score = len(found) / len(keywords) if keywords else 0.0

        return {
            "score": round(score, 4),
            "found": found,
            "missing": missing,
            "found_count": len(found),
            "total_keywords": len(keywords)
        }

    # METRIC 3: Retrieval Quality
    def retrieval_quality_score(
        self,
        retrieved_chunks: list[dict],
        expected_source_doc: str
    ) -> dict:

        retrieved_sources = [
            chunk["metadata"].get("source_file", "unknown")
            for chunk in retrieved_chunks
        ]

        best_rank = None
        for i, source in enumerate(retrieved_sources):
            if expected_source_doc in source:
                best_rank = i + 1  # 1-indexed
                break

        return {
            "correct_retrieved": best_rank is not None,
            "best_rank": best_rank,
            "retrieved_sources": retrieved_sources
        }

    # COMBINED: Evaluate a single Q&A pair
    def evaluate_one(
        self,
        question: str,
        generated_answer: str,
        expected_answer: str,
        keywords: list[str],
        retrieved_chunks: list[dict],
        expected_source_doc: str
    ) -> dict:

        cos_sim = self.cosine_similarity_score(generated_answer, expected_answer)
        kw_result = self.keyword_overlap_score(generated_answer, keywords)
        retrieval_result = self.retrieval_quality_score(retrieved_chunks, expected_source_doc)

        return {
            "question": question,
            "generated_answer": generated_answer,
            "expected_answer": expected_answer,
            "cosine_similarity": cos_sim,
            "keyword_overlap": kw_result,
            "retrieval_quality": retrieval_result
        }

    # Summarize results across all questions
    def summarize_results(self, all_results: list[dict]) -> dict:

        if not all_results:
            return {}

        cos_scores = [r["cosine_similarity"] for r in all_results]
        kw_scores = [r["keyword_overlap"]["score"] for r in all_results]
        correct_retrievals = [
            r["retrieval_quality"]["correct_retrieved"] for r in all_results
        ]

        summary = {
            "total_questions": len(all_results),
            "avg_cosine_similarity": round(np.mean(cos_scores), 4),
            "avg_keyword_overlap": round(np.mean(kw_scores), 4),
            "retrieval_accuracy": round(sum(correct_retrievals) / len(correct_retrievals), 4),
            "retrieval_accuracy_count": f"{sum(correct_retrievals)}/{len(correct_retrievals)}",
        }

        return summary

    # QUALITATIVE: Human evaluation template
    @staticmethod
    def print_human_eval_rubric(question: str, generated_answer: str):
        print("\n" + "=" * 60)
        print("HUMAN EVALUATION")
        print("=" * 60)
        print(f"QUESTION: {question}")
        print(f"\nGENERATED ANSWER:\n{generated_answer}")
        print("\n--- Rate the answer (1=Poor, 5=Excellent) ---")
        print("1. COHERENCE (Is the answer clear and logically structured?)")
        print("   1=Confusing  2=Somewhat clear  3=Okay  4=Clear  5=Very clear")
        print("\n2. COMPLETENESS (Does it cover all key points?)")
        print("   1=Misses most  2=Misses some  3=Partial  4=Good  5=Comprehensive")
        print("\n3. FACTUAL CORRECTNESS (Is the information accurate?)")
        print("   1=Mostly wrong  2=Some errors  3=Mostly right  4=Good  5=Fully correct")
        print("=" * 60)

    @staticmethod
    def save_results(all_results: list[dict], summary: dict, output_path: str):
        output = {
            "evaluation_date": datetime.now().isoformat(),
            "summary": summary,
            "detailed_results": all_results
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"\n[EVAL] Results saved to: {output_path}")
