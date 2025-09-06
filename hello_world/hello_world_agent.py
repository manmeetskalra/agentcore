# my_agent.py
from bedrock_agentcore import BedrockAgentCoreApp
from strands import Agent

app = BedrockAgentCoreApp()

agent = Agent(
    model="us.anthropic.claude-3-7-sonnet-20250219-v1:0"
)

@app.entrypoint
def invoke(payload):
    user_message = payload.get("prompt", "Hello! How can I help you today?")
    result = agent(user_message)
    msg = result.message
    text = getattr(msg, "text", None)
    if text is None:
        # fallback if message is {"role": "...", "content":[{"text": "..."}]}
        text = "".join(part.get("text","") for part in (msg.get("content") or []))
    return {"result": text}
# def invoke(payload):
#     user_message = payload.get("prompt", "Hello! How can I help you today?")
#     result = agent(user_message)             # run the LLM/agent
#     return {"result": result.message}

if __name__ == "__main__":
    app.run()  # exposes /invocations and /ping on :8080

