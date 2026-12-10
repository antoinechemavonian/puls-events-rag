"""Évalue le système RAG sur le jeu annoté.

Métriques :
- taux de récupération : l'événement attendu est-il dans les sources ?
- verdict d'un LLM juge (correcte / partielle / incorrecte) comparé à la réponse annotée
- score global = (correctes + 0,5 x partielles) / questions jugées
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI

from rag.chain import get_chain
from rag.evaluation import parse_verdict, retrieval_hit, summarize

JUDGE_PROMPT = """Tu évalues la réponse d'un chatbot d'événements culturels.

Question : {question}
Réponse de référence (annotée par un humain) : {reference}
Réponse du chatbot : {answer}

La réponse du chatbot a-t-elle le même sens et contient-elle les mêmes informations essentielles (titre, lieu, date) que la référence ?
Réponds par UN SEUL mot : correcte, partielle ou incorrecte."""


def main():
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--eval-set", default="eval/eval_set.json")
    p.add_argument("--output", default="eval/results.json")
    p.add_argument("--min-score", type=float, default=0.0,
                   help="Code de sortie 1 si le score est inférieur (utile en CI)")
    p.add_argument("--sleep", type=float, default=1.0, help="Pause entre questions (limites de débit)")
    a = p.parse_args()

    items = json.loads(Path(a.eval_set).read_text(encoding="utf-8"))
    chain = get_chain()
    judge = ChatMistralAI(model=os.getenv("MISTRAL_JUDGE_MODEL", "mistral-small-latest"),
                          temperature=0)

    results = []
    for item in items:
        out = chain.invoke(item["question"])
        verdict = parse_verdict(judge.invoke(JUDGE_PROMPT.format(
            question=item["question"], reference=item["reference_answer"],
            answer=out["answer"])).content)
        results.append({**item, "answer": out["answer"],
                        "sources": [s["titre"] for s in out["sources"]],
                        "hit": retrieval_hit(item, out["sources"]), "verdict": verdict})
        print(f"{item['id']} | hit={results[-1]['hit']} | {verdict} | {item['question'][:60]}")
        time.sleep(a.sleep)

    summary = summarize(results)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps({"summary": summary, "results": results},
                                         ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nRésumé :", json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["score"] is None or summary["score"] < a.min_score:
        sys.exit(1)


if __name__ == "__main__":
    main()
