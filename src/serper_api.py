"""Serper search client. Credentials are needed only for live searches."""
import os

import requests
from dotenv import load_dotenv


def google_search_serper(query, page=1):
    load_dotenv()
    key = os.getenv("SERPER_API")
    if not key:
        raise RuntimeError("Set SERPER_API in the environment or .env")
    response = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": key},
        json={"q": query, "page": page},
        timeout=20,
        allow_redirects=False,
    )
    response.raise_for_status()
    return [hit["link"] for hit in response.json().get("organic", [])
            if isinstance(hit.get("link"), str) and hit["link"]]
