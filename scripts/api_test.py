"""Test fonctionnel de l'API en marche : python scripts/api_test.py [URL]"""
import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def check(name, condition):
    print(("OK   " if condition else "ÉCHEC"), name)
    return condition


with httpx.Client(base_url=BASE, timeout=60) as c:
    results = []

    r = c.get("/health")
    results.append(check("GET /health -> index chargé",
                         r.status_code == 200 and r.json()["status"] == "ok"))

    r = c.post("/ask", json={"question": "Quels concerts de jazz puis-je voir prochainement ?"})
    ok = r.status_code == 200 and r.json()["answer"].strip() != ""
    results.append(check("POST /ask -> réponse générée", ok))
    if ok:
        print("   Réponse :", r.json()["answer"][:300].replace("\n", " "))
        print("   Sources :", [s["titre"] for s in r.json()["sources"]])

    results.append(check("POST /ask question vide -> 422",
                         c.post("/ask", json={"question": ""}).status_code == 422))
    results.append(check("POST /rebuild sans clé -> refusé",
                         c.post("/rebuild").status_code in (401, 503)))

sys.exit(0 if all(results) else 1)
