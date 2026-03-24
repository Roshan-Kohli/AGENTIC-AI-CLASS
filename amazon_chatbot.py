"""
Amazon Customer Service Chatbot
=================================
Built from starter code:
  https://github.com/myrah/build-ai-agents-and-chatbots-with-langgraph-2021112

Changes from starter:
  - AzureChatOpenAI  ->  ChatOpenAI  (standard OpenAI API)
  - API key loaded from .env file    (not hard-coded)
  - Laptop store     ->  Amazon customer service
  - Three distinct agents:
      1. OrderStatusAgent    (custom agent  - code_04 pattern)
      2. RefundPolicyAgent   (create_react_agent - code_03 pattern)
      3. ProductRecAgent     (create_react_agent - code_03 pattern)
  - Router dispatches between them   (code_06 RouterAgent pattern)
  - LangGraph MemorySaver on each agent for multi-turn memory
"""


# ============================================================
# Section 1 — Setup Models
# Replaces AzureChatOpenAI with ChatOpenAI (OpenAI API).
# API key is loaded from .env — never hard-coded.
# ============================================================
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import os

#Load environment variables from .env file (keeps API key out of source code)
load_dotenv()

#Setup the LLM using the standard OpenAI API
model = ChatOpenAI(
    model="gpt-4o",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY")
)


# ============================================================
# Section 2 — Mock Amazon Order Data
# Simulates the orders database (like "Laptop Orders.csv" in starter code)
# ============================================================
import pandas as pd

#Load Amazon order data into a Pandas dataframe (mirrors starter code CSV pattern)
amazon_orders_df = pd.DataFrame({
    "Order ID":        ["AMZ-1001", "AMZ-1002", "AMZ-1003", "AMZ-1004", "AMZ-1005"],
    "Customer":        ["Alice Johnson", "Bob Smith", "Carol White", "David Lee", "Eve Brown"],
    "Product":         ["Echo Dot (5th Gen)", "Kindle Paperwhite",
                        "Fire TV Stick 4K",   "AirPods Pro (2nd Gen)", "Ring Video Doorbell"],
    "Category":        ["Smart Home", "E-Reader", "Streaming", "Audio", "Security"],
    "Quantity":        [2, 1, 1, 1, 2],
    "Price":           [49.99, 139.99, 49.99, 249.00, 99.99],
    "Status":          ["Delivered", "In Transit", "Processing", "Delivered", "Shipped"],
    "Order Date":      ["2025-03-01", "2025-03-10", "2025-03-18", "2025-02-28", "2025-03-15"],
    "Delivery Date":   ["2025-03-04", "2025-03-14", "2025-03-22", "2025-03-03", "2025-03-19"],
    "Return By":       ["2025-04-03", "2025-04-13", "2025-04-21", "2025-04-02", "2025-04-18"],
})

print(amazon_orders_df)

#Product catalog for recommendation agent
amazon_products = [
    {"name":"Echo Dot (5th Gen)",    "category":"Smart Home", "price":49.99,  "rating":4.7,
     "desc":"Compact Alexa smart speaker. Best for music, smart home control, and alarms."},
    {"name":"Echo Show 8",           "category":"Smart Home", "price":149.99, "rating":4.6,
     "desc":"8-inch smart display with Alexa. Great for video calls and streaming."},
    {"name":"Kindle Paperwhite",     "category":"E-Reader",   "price":139.99, "rating":4.8,
     "desc":"Waterproof e-reader. 6-week battery life, adjustable warm light."},
    {"name":"Fire TV Stick 4K",      "category":"Streaming",  "price":49.99,  "rating":4.6,
     "desc":"4K Ultra HD streaming. Supports Netflix, Prime Video, Disney+."},
    {"name":"AirPods Pro (2nd Gen)", "category":"Audio",      "price":249.00, "rating":4.9,
     "desc":"Active noise cancellation, spatial audio, MagSafe charging case."},
    {"name":"Ring Video Doorbell",   "category":"Security",   "price":99.99,  "rating":4.5,
     "desc":"1080p HD video doorbell. Motion alerts, two-way talk, Alexa support."},
    {"name":"Echo Buds (2nd Gen)",   "category":"Audio",      "price":119.99, "rating":4.5,
     "desc":"ANC earbuds with Alexa. 5-hour battery, wireless charging case."},
    {"name":"Fire TV Omni 55-inch",  "category":"TV",         "price":559.99, "rating":4.4,
     "desc":"55-inch 4K UHD smart TV with hands-free Alexa, Dolby Vision HDR."},
]


# ============================================================
# Section 3 — Tools
# Each tool is decorated with @tool (same pattern as starter code).
# Tools are assigned to agents in later sections.
# ============================================================
from langchain_core.tools import tool

# ---------- Tools for Order Status Agent ----------

@tool
def get_order_details(order_id: str) -> str:
    """
    Returns the details of an Amazon order given its order ID (format: AMZ-XXXX).
    Returns product name, quantity, price, status, and expected delivery date.
    If no matching order is found, returns -1.
    """
    #Filter the dataframe for the given order ID (exact match)
    match_df = amazon_orders_df[amazon_orders_df["Order ID"] == order_id]

    #If no match found, return -1 (same convention as starter code)
    if len(match_df) == 0:
        return -1
    else:
        row = match_df.iloc[0].to_dict()
        return (
            f"Order ID: {row['Order ID']}\n"
            f"Product: {row['Product']}  (Qty: {row['Quantity']})\n"
            f"Status: {row['Status']}\n"
            f"Order Date: {row['Order Date']}\n"
            f"Estimated Delivery: {row['Delivery Date']}\n"
            f"Total: ${row['Price'] * row['Quantity']:.2f}"
        )

@tool
def update_order_quantity(order_id: str, new_quantity: int) -> bool:
    """
    Updates the quantity of an Amazon order given its order ID and the new quantity.
    Returns True if the update was successful, False (or -1) if the order was not found.
    """
    #Find matching order
    match_df = amazon_orders_df[amazon_orders_df["Order ID"] == order_id]

    if len(match_df) == 0:
        return -1
    else:
        #Update quantity in the dataframe
        amazon_orders_df.loc[
            amazon_orders_df["Order ID"] == order_id, "Quantity"
        ] = new_quantity
        return True


# ---------- Tools for Refund Policy Agent ----------

@tool
def check_return_eligibility(order_id: str) -> str:
    """
    Checks whether a specific Amazon order is eligible for return or refund.
    Takes an order ID (format AMZ-XXXX) and returns eligibility status and return deadline.
    If no matching order is found, returns -1.
    """
    from datetime import date

    match_df = amazon_orders_df[amazon_orders_df["Order ID"] == order_id]

    if len(match_df) == 0:
        return -1

    row = match_df.iloc[0].to_dict()
    today = date.today()
    return_by = date.fromisoformat(row["Return By"])
    eligible = today <= return_by

    if eligible:
        eligibility_msg = f"ELIGIBLE for return (return window closes {row['Return By']})"
    else:
        eligibility_msg = f"NOT eligible — return window closed on {row['Return By']}"

    return (
        f"Order {row['Order ID']} — {row['Product']}\n"
        f"Status: {row['Status']}\n"
        f"Return Eligibility: {eligibility_msg}"
    )

@tool
def get_return_policy() -> str:
    """
    Returns Amazon's standard return and refund policy information.
    Call this when the customer asks about general return/refund rules.
    """
    return """
Amazon Return & Refund Policy:
- Most items sold by Amazon: 30-day return window from delivery date
- Amazon devices (Echo, Kindle, Fire TV): 30-day return window
- Third-party seller items: policy varies — check the seller's return policy
- Refund processing time: 3-5 business days after item is received at warehouse
- Refund methods: original payment method, Amazon gift card, or store credit
- Free returns: available on items fulfilled by Amazon (prepaid shipping label provided)
- Non-returnable: digital downloads, hazardous materials, customized/personalized items
- How to start a return: Amazon.com > Orders > Return or Replace Items
"""


# ---------- Tools for Product Recommendation Agent ----------

@tool
def recommend_products(category: str = "", max_price: float = 0.0) -> str:
    """
    Returns Amazon product recommendations filtered by category and/or maximum price.
    Category options: Smart Home, Audio, Streaming, Security, E-Reader, TV.
    Set max_price=0 to skip price filtering.
    Returns up to 4 matching products with name, price, rating, and description.
    """
    results = amazon_products

    #Filter by category if specified
    if category:
        results = [p for p in results
                   if category.lower() in p["category"].lower()]

    #Filter by max price if specified
    if max_price > 0:
        results = [p for p in results if p["price"] <= max_price]

    if not results:
        return "No products match those criteria. Try a different category or higher budget."

    #Return up to 4 results (mirrors get_order_details pattern of limiting output)
    lines = []
    for p in results[:4]:
        lines.append(
            f"- {p['name']}  |  ${p['price']:.2f}  |  Rating: {p['rating']}/5\n"
            f"  {p['desc']}"
        )
    return "\n\n".join(lines)


# ============================================================
# Section 4 — Custom Order Status Agent
# Mirrors the OrdersAgent class from code_04_XX exactly:
#   - Manual StateGraph with "llm" and "tools" nodes
#   - call_llm / is_tool_call / call_tools methods
#   - MemorySaver checkpointer for multi-turn memory
#   - Exposes .agent_graph (compiled graph) for use by router
# ============================================================
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Annotated
import operator
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, ToolMessage
import json

#State class that keeps track of all messages in the conversation
class AmazonAgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]

# -----------------------------------------------------------------------
# Custom agentic class — mirrors OrdersAgent from code_04_XX
# -----------------------------------------------------------------------
class OrderStatusAgent:

    #Setup the agent graph, tools and memory
    def __init__(self, model, tools, system_prompt, debug=False):

        self.system_prompt = system_prompt
        self.debug = debug

        #Build the LangGraph StateGraph manually (same structure as code_04)
        agent_graph = StateGraph(AmazonAgentState)
        agent_graph.add_node("order_llm",   self.call_llm)
        agent_graph.add_node("order_tools", self.call_tools)

        #Conditional edge: if LLM wants to call a tool -> tools node, else END
        agent_graph.add_conditional_edges(
            "order_llm",
            self.is_tool_call,
            {True: "order_tools", False: END}
        )
        agent_graph.add_edge("order_tools", "order_llm")

        #Graph starts at the LLM node
        agent_graph.set_entry_point("order_llm")

        #MemorySaver stores conversation across turns (requirement: 3+ turns)
        self.memory = MemorySaver()

        #Compile the graph with memory checkpointer
        self.agent_graph = agent_graph.compile(checkpointer=self.memory)

        #Build a tool lookup dictionary for fast dispatch
        self.tools = {tool.name: tool for tool in tools}
        if self.debug:
            print("\nOrder Status Tools loaded:", self.tools)

        #Bind tools to the LLM so it can request tool calls
        self.model = model.bind_tools(tools)

    #Call the LLM with the current message history
    def call_llm(self, state: AmazonAgentState):
        messages = state["messages"]

        #Prepend system prompt to every LLM call (defines agent's role)
        if self.system_prompt:
            messages = [SystemMessage(content=self.system_prompt)] + messages

        #Invoke the LLM and return the result as a new message
        result = self.model.invoke(messages)
        if self.debug:
            print(f"\nOrder LLM returned: {result}")
        return {"messages": [result]}

    #Check whether the LLM's last response is a tool call request
    def is_tool_call(self, state: AmazonAgentState):
        last_message = state["messages"][-1]
        #Return True if the message contains tool calls
        if len(last_message.tool_calls) > 0:
            return True
        else:
            return False

    #Execute the tool(s) requested by the LLM
    def call_tools(self, state: AmazonAgentState):
        tool_calls = state["messages"][-1].tool_calls
        results = []

        #The LLM may request multiple tool calls in one response
        for tool in tool_calls:
            #Handle unknown tool name gracefully
            if tool["name"] not in self.tools:
                print(f"Unknown tool: {tool['name']}")
                result = "Invalid tool. Please retry."
            else:
                #Execute the tool and collect the result
                result = self.tools[tool["name"]].invoke(tool["args"])

            #Wrap the result in a ToolMessage for the next LLM call
            results.append(ToolMessage(
                tool_call_id=tool["id"],
                name=tool["name"],
                content=str(result)
            ))

        if self.debug:
            print(f"\nOrder Tools returned: {results}")
        return {"messages": results}


#System prompt that defines the Order Status agent's role
order_status_system_prompt = """
    You are a professional Amazon Order Status Assistant.
    Help customers track their orders and check delivery status.
    Use the available tools to look up order details by order ID (format: AMZ-XXXX).
    You can also update the quantity of an order if requested.
    Do NOT reveal information about other customers' orders.
    If the order ID is not found, politely inform the customer and ask them to verify.
    Handle greetings and small talk with professional, friendly responses.
    """

#Create the Order Status Agent instance
order_status_agent = OrderStatusAgent(
    model=model,
    tools=[get_order_details, update_order_quantity],
    system_prompt=order_status_system_prompt,
    debug=False
)


# ============================================================
# Section 5 — Refund Policy Agent & Product Rec Agent
# Uses create_react_agent from langgraph.prebuilt (same pattern
# as product_QnA_agent in code_03_XX).
# MemorySaver is passed as checkpointer for conversation memory.
# ============================================================
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import AIMessage

#System prompt for the Refund Policy Agent
refund_system_prompt = SystemMessage("""
    You are a professional Amazon Returns and Refunds Specialist.
    Help customers understand Amazon's return and refund policies.
    Use available tools to check if a specific order is eligible for return,
    and to explain the general return policy.
    Guide customers step-by-step through the return process.
    Always be empathetic and solution-oriented.
    """)

#MemorySaver enables multi-turn conversation memory (same as code_03 pattern)
refund_checkpointer = MemorySaver()

#Create the Refund Policy Agent using prebuilt create_react_agent (code_03 pattern)
refund_agent = create_react_agent(
    model=model,
    tools=[check_return_eligibility, get_return_policy],
    state_modifier=refund_system_prompt,
    debug=False,
    checkpointer=refund_checkpointer
)

# -----------------------------------------------------------------------

#System prompt for the Product Recommendation Agent
product_rec_system_prompt = SystemMessage("""
    You are a professional Amazon Product Recommendation Specialist.
    Help customers find the best Amazon products based on their needs and budget.
    Use the recommend_products tool to find products by category and/or price.
    Available categories: Smart Home, Audio, Streaming, Security, E-Reader, TV.
    Highlight key features, ratings, and value for money.
    If the customer mentions a budget, use it as the max_price filter.
    """)

#MemorySaver for product recommendation conversation memory
product_checkpointer = MemorySaver()

#Create the Product Recommendation Agent using prebuilt create_react_agent
product_rec_agent = create_react_agent(
    model=model,
    tools=[recommend_products],
    state_modifier=product_rec_system_prompt,
    debug=False,
    checkpointer=product_checkpointer
)


# ============================================================
# Section 6 — Agent Node Wrappers
# Mirrors the agent_node helper function and functools.partial
# pattern from code_06_XX exactly.
# ============================================================
import functools
from langchain_core.runnables import RunnableConfig

def agent_node(state, agent, name, config: RunnableConfig):
    """
    Helper function that wraps a sub-agent as a LangGraph node.
    Extracts the thread_id from config so each agent uses the same
    conversation thread (enabling cross-turn memory).
    Pattern taken directly from code_06_XX.
    """
    #Extract thread ID so sub-agent memory is keyed to this conversation
    thread_id = (
        (config.get("metadata") or {}).get("thread_id")
        or (config.get("configurable") or {}).get("thread_id",
            __import__("uuid").uuid4().__str__())
    )
    agent_config = {"configurable": {"thread_id": thread_id}}

    #Invoke the sub-agent with current state and thread config
    result = agent.invoke(state, agent_config)

    #Convert agent output to an AIMessage for the router's state
    if isinstance(result, ToolMessage):
        pass
    else:
        final_result = AIMessage(result["messages"][-1].content)
    return {"messages": [final_result]}


#Create node wrappers using functools.partial (same as code_06 pattern).
#For the custom agent, we pass .agent_graph (the compiled graph).
#For prebuilt agents, we pass the agent directly.
order_status_node = functools.partial(
    agent_node,
    agent=order_status_agent.agent_graph,   #Custom agent: pass .agent_graph
    name="OrderStatus_Agent"
)

refund_node = functools.partial(
    agent_node,
    agent=refund_agent,                      #Prebuilt agent: pass directly
    name="Refund_Agent"
)

product_rec_node = functools.partial(
    agent_node,
    agent=product_rec_agent,                 #Prebuilt agent: pass directly
    name="ProductRec_Agent"
)


# ============================================================
# Section 7 — Router Agent
# Mirrors the RouterAgent class from code_06_XX exactly:
#   - RouterAgentState TypedDict
#   - call_llm / find_route / respond_smalltalk methods
#   - Conditional edges dispatch to sub-agent nodes
#   - No checkpointer on router (memory lives in sub-agents)
# ============================================================
class RouterAgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]

class RouterAgent:

    def __init__(self, model, system_prompt, smalltalk_prompt, debug=False):

        self.system_prompt  = system_prompt
        self.smalltalk_prompt = smalltalk_prompt
        self.model  = model
        self.debug  = debug

        #Build the router graph with one node per sub-agent (same as code_06)
        router_graph = StateGraph(RouterAgentState)
        router_graph.add_node("Router",      self.call_llm)
        router_graph.add_node("Order_Agent",  order_status_node)
        router_graph.add_node("Refund_Agent", refund_node)
        router_graph.add_node("Product_Agent",product_rec_node)
        router_graph.add_node("Small_Talk",   self.respond_smalltalk)

        #Router decides which node to call next based on LLM output
        router_graph.add_conditional_edges(
            "Router",
            self.find_route,
            {
                "ORDER":     "Order_Agent",
                "REFUND":    "Refund_Agent",
                "PRODUCT":   "Product_Agent",
                "SMALLTALK": "Small_Talk",
                "END":       END
            }
        )

        #Each sub-agent node goes to END after responding (one-way routing)
        router_graph.add_edge("Order_Agent",   END)
        router_graph.add_edge("Refund_Agent",  END)
        router_graph.add_edge("Product_Agent", END)
        router_graph.add_edge("Small_Talk",    END)

        #Start at the Router node
        router_graph.set_entry_point("Router")

        #Compile without checkpointer — memory is handled by sub-agents
        self.router_graph = router_graph.compile()

    #Call the LLM to classify the user's intent
    def call_llm(self, state: RouterAgentState):
        messages = state["messages"]
        if self.debug:
            print(f"Router received: {messages}")

        #System prompt tells the LLM to output only a routing keyword
        if self.system_prompt:
            messages = [SystemMessage(content=self.system_prompt)] + messages

        result = self.model.invoke(messages)
        if self.debug:
            print(f"Router classified as: {result}")
        return {"messages": [result]}

    #Handle small talk / greetings directly in the router
    def respond_smalltalk(self, state: RouterAgentState, config: RunnableConfig):
        messages = state["messages"]
        if self.debug:
            print(f"Small talk handler received: {messages}")

        messages = [SystemMessage(content=self.smalltalk_prompt)] + messages
        result = self.model.invoke(messages)
        if self.debug:
            print(f"Small talk response: {result}")
        return {"messages": [result]}

    #Read the LLM's routing decision and return the destination node name
    def find_route(self, state: RouterAgentState):
        last_message = state["messages"][-1]
        #The routing keyword is in the message content
        destination = last_message.content.strip().upper()

        if self.debug:
            print(f"Routing to: {destination}")

        #Map to known routes, default to END for unrecognized input
        for keyword in ["ORDER", "REFUND", "PRODUCT", "SMALLTALK"]:
            if keyword in destination:
                return keyword
        return "END"


#System prompt for the Router — defines the keywords it must output
router_system_prompt = """
You are a Router for Amazon Customer Service. Analyze the customer's message
and choose exactly ONE of these routing destinations:

ORDER     - Customer is asking about an existing order: status, tracking,
            delivery date, order details, or wants to modify an order.
REFUND    - Customer is asking about returns, refunds, return eligibility,
            return window, how to return an item, or refund methods.
PRODUCT   - Customer wants product recommendations, suggestions, comparisons,
            or is asking what to buy within a category or budget.
SMALLTALK - Customer is making small talk: greetings, goodbyes, thank you,
            general chitchat not related to orders, refunds, or products.
END       - Default when the message does not fit any of the above.

Respond with ONLY the single keyword. Do not add any other text.
"""

#System prompt for the small-talk handler
smalltalk_system_prompt = """
You are a friendly Amazon Customer Service representative.
Respond warmly and professionally to greetings, goodbyes, and general conversation.
Let the customer know you can help with:
  1. Order status and tracking
  2. Returns and refunds
  3. Product recommendations
Keep your response brief and welcoming.
"""

#Create the Router Agent instance
router_agent = RouterAgent(
    model=model,
    system_prompt=router_system_prompt,
    smalltalk_prompt=smalltalk_system_prompt,
    debug=False
)


# ============================================================
# Section 8 — Run the Amazon Customer Service Chatbot
# Mirrors the execution pattern from code_06_XX:
#   - Create a UUID thread for memory continuity
#   - Send user messages through the router
#   - Print each response
# Demonstrates: all 3 agent types + multi-turn memory (3+ turns)
# ============================================================
import uuid

#Send a sequence of messages to the chatbot and print responses.
#This shows all three inquiry types and at least 3 back-and-forth turns.
user_inputs = [
    #--- Small talk (SMALLTALK route) ---
    "Hello! How are you doing today?",

    #--- Order status (ORDER route) — Turn 1 ---
    "Can you check the status of my order AMZ-1002?",

    #--- Order status (ORDER route) — Turn 2 (follow-up, tests memory) ---
    "When will it arrive exactly?",

    #--- Order quantity update (ORDER route) — Turn 3 ---
    "Actually, can you change the quantity of order AMZ-1002 to 2?",

    #--- Refund policy (REFUND route) — Turn 1 ---
    "I want to return order AMZ-1002. Is it eligible?",

    #--- Refund general policy (REFUND route) — Turn 2 ---
    "What is Amazon's general return policy?",

    #--- Product recommendations (PRODUCT route) — Turn 1 ---
    "I'm looking for a smart home device under $60.",

    #--- Product follow-up (PRODUCT route) — Turn 2 (tests memory) ---
    "Which of those has the best rating?",

    #--- Goodbye (SMALLTALK route) ---
    "Thanks for all your help, goodbye!"
]

#Create a single thread ID for the entire conversation.
#All sub-agents will use the same thread_id so memory is shared.
thread_id = str(uuid.uuid4())
config = {
    "configurable": {"thread_id": thread_id},
    "metadata":     {"thread_id": thread_id}
}

print("=" * 65)
print("  Amazon Customer Service Chatbot")
print("=" * 65)

for user_input in user_inputs:
    print(f"\n{'─'*65}")
    print(f"USER : {user_input}")

    #Format the user message and send to the router
    user_message = {"messages": [HumanMessage(user_input)]}
    ai_response  = router_agent.router_graph.invoke(user_message, config=config)

    #Print the final response from whichever sub-agent handled the request
    print(f"\nAGENT: {ai_response['messages'][-1].content}")

print(f"\n{'='*65}")
