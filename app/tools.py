import requests
from typing import List, Dict, Any

def pubmed_search(query: str, limit: int = 5):
    """
    Searches EuropePMC (PubMed source) and returns real papers.

    Args:
        query (str): PubMed-style search query
        limit (int): Maximum number of results to return

    Returns:
        dict: {"papers": [ {pmid, title, abstract, year, journal, link}, ... ]}
    """
    url = (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
        f"query=({query}) AND src:med&resultType=core&format=json&pageSize={limit}"
    )
    resp = requests.get(url, timeout=30)
    data = resp.json()

    hits = data.get("resultList", {}).get("result", [])
    papers = []
    for hit in hits:
        pmid = hit.get("pmid")
        if not pmid:
            continue
        papers.append({
        "pmid": pmid,
        "title": hit.get("title"),
        "abstract": hit.get("abstractText") or hit.get("abstract") or None,
        "year": hit.get("pubYear"),
        "journal": hit.get("journalInfo", {}).get("journal", {}).get("title"),
        "link": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    })

    return {"papers": papers}
