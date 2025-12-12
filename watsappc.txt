import os
from dotenv import load_dotenv
load_dotenv()

# =====================
# STEP 1 — LANGSMITH + LITELLM CALL
# =====================
from litellm import completion, token_counter, Retry, trace
from langsmith import Client
from langchain_core.callbacks import traceable

client = Client()

@trace
@traceable
def call_llm(prompt: str):
    response = completion(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        retry=Retry(max_retries=3, backoff_factor=2)
    )
    return response["choices"][0]["message"]["content"]

# =====================
# STEP 2 — LlamaIndex Vector Store
# =====================
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.llms.openai import OpenAI

documents = SimpleDirectoryReader("data").load_data()
print("Loaded", len(documents), "documents")

llm_index = OpenAI(model="gpt-4o")
index = VectorStoreIndex.from_documents(documents, llm=llm_index)
query_engine = index.as_query_engine()

# =====================
# STEP 3 — LANGCHAIN AGENT
# =====================
from langchain import PromptTemplate, StructuredOutputParser, ResponseSchema
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_openai_functions_agent, AgentExecutor

# PromptTemplate
prompt = PromptTemplate(
    input_variables=["query"],
    template="You are a WhatsApp support agent. Answer this: {query}"
)

# ChatModel
chat_model = init_chat_model("gpt-4o")

# Tools
@tool
def order_lookup(order_id: str):
    return f"Order {order_id} is processing."

@tool
def escalate_to_human(msg: str):
    return "Escalated to human agent."

tools = [order_lookup, escalate_to_human]

# Output schema
response_schema = [
    ResponseSchema(name="answer", description="Final response to user"),
    ResponseSchema(name="intent", description="Detected customer intent"),
]

output_parser = StructuredOutputParser.from_response_schemas(response_schema)

# Agent
agent = create_openai_functions_agent(
    llm=chat_model,
    tools=tools,
    prompt=prompt
)
executor = AgentExecutor(agent=agent, tools=tools)

# =====================
# STEP 4 — LANGGRAPH WORKFLOW
# =====================
from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional

class State(TypedDict):
    user_msg: str
    intent: Optional[str]
    docs: Optional[str]
    reply: Optional[str]
    escalate: bool

# Nodes
def classify_intent(state: State):
    # Real intent detection via LangChain agent
    result = executor.invoke({"query": state["user_msg"]})
    state["intent"] = result.get("intent", "general")
    return state

def retrieve_docs(state: State):
    # Fetch docs from LlamaIndex
    docs = query_engine.query(state["user_msg"])
    state["docs"] = str(docs)
    return state

def generate_reply(state: State):
    # Generate final reply via LangChain agent
    result = executor.invoke({"query": state["user_msg"]})
    state["reply"] = result.get("answer", "Sorry, I don't know.")
    return state

def escalate(state: State):
    state["reply"] = "Forwarded to human agent"
    return state

graph = StateGraph(State)
graph.add_node("classify_intent", classify_intent)
graph.add_node("retrieve_docs", retrieve_docs)
graph.add_node("generate_reply", generate_reply)
graph.add_node("escalate", escalate)

graph.set_entry_point("classify_intent")
graph.add_edge("classify_intent", "retrieve_docs")
graph.add_edge("retrieve_docs", "generate_reply")

def should_escalate(state):
    return "yes" if state["escalate"] else "no"

graph.add_conditional_edges(
    "generate_reply",
    should_escalate,
    {"yes": "escalate", "no": END}
)

compiled_graph = graph.compile()

# =====================
# STEP 5 — FASTAPI + TWILIO WHATSAPP
# =====================
from fastapi import FastAPI, Request
from twilio.rest import Client as TwilioClient
from twilio.twiml.messaging_response import MessagingResponse

app = FastAPI()

# Twilio credentials from env
twilio_client = TwilioClient(
    account_sid=os.getenv("TWILIO_SID"),
    auth_token=os.getenv("TWILIO_TOKEN")
)
whatsapp_number = os.getenv("TWILIO_WHATSAPP_NUMBER")  # "whatsapp:+1234567890"

@app.post("/webhook")
async def whatsapp_webhook(request: Request):
    data = await request.form()
    incoming_msg = data.get("Body")
    from_number = data.get("From")

    # Run LangGraph workflow
    state_input = {"user_msg": incoming_msg, "escalate": False}
    result = compiled_graph.invoke(state_input)
    reply_text = result["reply"]

    # Send reply via Twilio
    twilio_client.messages.create(
        body=reply_text,
        from_=whatsapp_number,
        to=from_number
    )

    return MessagingResponse()

# =====================
# STEP 6 — RUN
# =====================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
