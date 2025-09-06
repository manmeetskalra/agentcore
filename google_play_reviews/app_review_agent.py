from bedrock_agentcore import BedrockAgentCoreApp
from strands import Agent, tool

import logging
from datetime import datetime
from typing import List, Dict, Any

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)



app = BedrockAgentCoreApp()

@tool
def get_google_app_id(app_name: str) -> str:
    """
    Finds the Google Play Store app ID for a given app name.
    For example, for 'Google', the app ID is 'com.google.android.googlequicksearchbox'.
    """
    try:
        from google_play_scraper import search
        search_results = search(app_name, n_hits=1)
        if not search_results:
            return f"No app found with the name '{app_name}'."
        return search_results[0]['app_id']
    except Exception as e:
        return f"An error occurred while searching for the app: {e}"


@tool
def get_google_play_app_review(app_id: str, country: str = 'us', rank: int = -1) -> str:
    """
    Gets app reviews from the Google Play Store for the given app ID and country.
    If 'rank' is specified (1-5), it filters reviews by that score.
    """
    try:
        from google_play_scraper import reviews
        # ... (implementation for fetching and formatting reviews)
    except Exception as e:
        return f"An error occurred while fetching reviews: {e}"


agent = Agent(
    model="us.anthropic.claude-3-7-sonnet-20250219-v1:0",
    tools=[get_google_app_id, get_google_play_app_review]
)




def analyze_app_reviews_core(store: str, app_name: str, country: str = "us", rank: int = -1):
    """
    Core analysis logic that directs the agent.
    """
    # Step 1: Get app ID
    app_id_message = f"Find the Google Play Store app ID for the app named '{app_name}'."
    app_id_result = agent(app_id_message)
    app_id = str(app_id_result).strip()
    logger.info(f"Found app ID: {app_id}")

    # Step 2: Get app reviews
    reviews_message = f"Get app reviews from {store} for the app with ID '{app_id}' in country '{country}'."
    reviews_result = agent(reviews_message)

    # Step 3: Analyze and summarize
    analysis_message = f"""
    Analyze the following app reviews for {app_name} (ID: {app_id}).
    {reviews_result}

    Your task:
    1. Identify common issues (e.g., price, network, content).
    2. Calculate the percentage for each review score (1-5 stars).
    3. Summarize the overall sentiment.
    4. Format your response in markdown.
    5. Translate your analysis to Chinese.
    """
    analysis_result = agent(analysis_message)

    return app_id, str(analysis_result)

@app.entrypoint
def invoke(payload):
    """
    Main entry point for AgentCore, following SDK Integration standards.
    """
    try:
        logger.info(f"Received request: {payload}")
        app_name = payload.get("app_name", "")
        store = payload.get("store", "Google Play")
        country = payload.get("country", "us")

        if not app_name:
            # Logic to extract app_name from a natural language prompt if needed
            return {"error": "app_name is required."}

        # Execute the core analysis
        app_id, analysis_result = analyze_app_reviews_core(store, app_name, country)

        # Format and return the result
        result = {
            "result": analysis_result,
            "app_id": app_id,
            "app_name": app_name,
            "store": store,
            "country": country,
            "timestamp": datetime.now().isoformat()
        }
        return result
    except Exception as e:
        logger.error(f"Error in invoke: {e}")
        return {"error": str(e)}

if __name__ == "__main__":
    logger.info("Starting App Reviews AgentCore service...")
    app.run()
