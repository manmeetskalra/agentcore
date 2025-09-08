from bedrock_agentcore import BedrockAgentCoreApp
from strands import Agent

import logging
from datetime import datetime
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


agent = Agent(
    model="us.anthropic.claude-3-7-sonnet-20250219-v1:0",
    tools=[]
)

app = BedrockAgentCoreApp()

@dataclass
class Review:
    reviewId: str
    userName: str
    score: int
    content: str
    at: str

def is_package_id(s: str) -> bool:
    return "." in s and " " not in s and s.lower() == s


def get_google_app_id(app_name: str) -> str:
    """
    Finds the Google Play Store app ID for a given app name.
    For example, for 'Google', the app ID is 'com.google.android.googlequicksearchbox'.
    """
    try:
        if is_package_id(app_name):
            return app_name.strip()
        from google_play_scraper import search
        search_results = search(app_name, n_hits=1)
        if not search_results:
            return f"No app found with the name '{app_name}'."
        return search_results[0]['app_id']
    except Exception as e:
        return f"An error occurred while searching for the app: {e}"



def get_google_play_app_reviews(app_id: str, country: str = 'us', lang: str = "en", count: int = 300, rank: int = -1) -> List[Review]:
    """
    Pulls up to `count` reviews (paged) and optionally filters by exact star rating.
    """

    try:
        from google_play_scraper import reviews, Sort
        all_reviews: List[Review] = []
        token = None

        remaining = max(1, count)
        while remaining > 0:
            batch_count = min(200, remaining)
            r, token = reviews(
                app_id,
                lang=lang,
                country=country,
                sort=Sort.NEWEST,
                count=batch_count,
                continuation_token=token,
            )

            for itm in r:
                if rank!=-1 and itm.get("score")!=rank:
                    continue
                all_reviews.append(
                    Review(
                        reviewId=itm.get("reviewId", ""),
                        userName=itm.get("userName", ""),
                        score=int(itm.get("score", 0) or 0),
                        content=itm.get("content", ""),
                        at=str(itm.get("at")),
                    )
                )

            remaining -= batch_count
            if not token:
                break

        return all_reviews
    except Exception as e:
        raise RuntimeError(f"Failed fetching reviews for '{app_id}': {e}")





def analyze_reviews_with_llm(
    app_name: str,
    app_id: str,
    raw_reviews: List[Review],
    translate_to: str = "Punjabi",
    section_title: str | None = None,
) -> str:
    from strands import Agent
    agent = Agent(model="us.anthropic.claude-3-7-sonnet-20250219-v1:0")

    default_titles = {
        "Punjabi": "ਪੰਜਾਬੀ ਸੰਖੇਪ",
        "Chinese": "中文总结",
        "Hindi": "हिंदी सारांश",
        "Spanish": "Resumen en Español",
        "French": "Résumé en français",
    }
    if not section_title:
        section_title = default_titles.get(translate_to, f"{translate_to} Summary")

    trimmed = raw_reviews[:200]

    lines = []
    for r in trimmed:
        txt = (r.content or "").replace("\n", " ").strip()
        lines.append(f"{r.score}|{txt}")

    reviews_block = "\n".join(lines) if lines else "(no reviews found)"

    prompt = f"""You are an app-reviews analyst.

    App: {app_name} (ID: {app_id})

    Reviews format: each line is "score|text" where score is 1..5.
    Reviews:
    {reviews_block}

    Your tasks:
    1) Identify common issues/topics (e.g., performance, crashes, ads, pricing, UX, network).
    2) Compute the % share of each star rating appearing in the provided lines (base only on these lines).
    3) Provide an overall sentiment summary with concrete, actionable insights (bulleted).
    4) Output must be valid Markdown with clear headings.
    5) After the English analysis, add a section titled '{section_title}' and provide a concise translation of your key findings in {translate_to} (not word-for-word; keep it natural).

    Be concise and factual. If no reviews are available, say so briefly.
    Return ONLY the final Markdown.
    """
    return str(agent(prompt)).strip()

def analyze_app_reviews_core(
    store: str,
    app_name: str,
    country: str = "us",
    rank: int = -1,
    count: int = 300,
    translate_to: str = "Punjabi",
) -> Tuple[str, str]:
    """
    Deterministic retrieval -> LLM analysis.
    Returns (app_id, analysis_markdown).
    """
    app_id = get_google_app_id(app_name)
    logger.info(f"Resolved app ID: {app_id}")

    raw_reviews = get_google_play_app_reviews(
        app_id=app_id,
        country=country,
        rank=rank,
        count=count,
    )
    logger.info(f"Fetched {len(raw_reviews)} reviews (after filtering)")

    analysis_md = analyze_reviews_with_llm(
        app_name=app_name,
        app_id=app_id,
        raw_reviews=raw_reviews,
        translate_to=translate_to
    )
    return app_id, analysis_md


@app.entrypoint
def invoke(payload: Dict[str, any]):
    """
    POST /invocations
    Body:
      {
        "app_name": "Facebook" OR "com.facebook.katana",
        "store": "Google Play",
        "country": "us",
        "rank": -1,
        "count": 300
      }
    """
    try:

        logger.info(f"Received request: {payload}")
        app_name = (payload.get("app_name") or "").strip()
        store = payload.get("store", "Google Play")
        country = payload.get("country", "us")
        rank = int(payload.get("rank", -1))
        count = int(payload.get("count", 300))

        translation_lang = payload.get("translation_lang", "Punjabi")


        if not app_name:
            return {"error": "app_name is required."}

        app_id, analysis_result = analyze_app_reviews_core(store=store, app_name=app_name, country=country, rank=rank, count=count, translate_to=translation_lang)

        result = {
            "result": analysis_result,
            "app_id": app_id,
            "app_name": app_name,
            "store": store,
            "country": country,
            "rank": rank,
            "count": count,
            "timestamp": datetime.now().isoformat()
        }
        return result
    except Exception as e:
        logger.error(f"Error in invoke: {e}")
        return {"error": str(e)}

if __name__ == "__main__":
    logger.info("Starting App Reviews AgentCore service...")
    app.run()
