"""
Streamlit App — Task 2: Function Calling over Customer Data (LLM-driven)
"""

import streamlit as st
import pandas as pd
import json
from datetime import datetime
from openai import OpenAI
import os
import string

# -------------------- Load data --------------------
CUSTOMERS_PATH = "./part2_funcs/data/customers.csv"
ORDERS_PATH = "./part2_funcs/data/orders.csv"

@st.cache_data
def load_data():
    customers = pd.read_csv(CUSTOMERS_PATH)
    orders = pd.read_csv(ORDERS_PATH)
    return customers, orders

customers_df, orders_df = load_data()

# -------------------- Helper utils --------------------
def mask_email(email: str) -> str:
    """l***@domain.com style masking"""
    if not isinstance(email, str) or "@" not in email:
        return "unknown"
    name, domain = email.split("@", 1)
    if len(name) < 2:
        return "*" + "@" + domain
    return name[0] + "***@" + domain



def normalize_order_id(oid: str) -> str:
    """Normalize order id: remove surrounding punctuation and spaces, convert to uppercase."""
    oid = oid.strip().upper()
    return oid.strip(string.punctuation)


# -------------------- Core functions --------------------
def get_order(order_id: str):

    """
    Retrieve the status, total, and masked customer email for a given order.

    This function normalizes the order ID, searches for it in the global 
    `orders_df` DataFrame, and fetches the corresponding customer information 
    from `customers_df`. The customer's email is masked for privacy.

    Args:
        order_id (str): The order ID to look up.

    Returns:
        dict: A dictionary containing order information or an error message.
            - "status" (str): The current status of the order.
            - "total" (float): The total amount of the order.
            - "masked_email" (str): The customer's email with sensitive parts masked.
            - "error" (str, optional): Present if the order is not found.

    Example:
        >>> get_order("C9")
        {"status": "settled", "total": 12.50, "masked_email": "j***@example.com"}

        >>> get_order("UNKNOWN")
        {"error": "Order C9 not found."}
    """

    oid = normalize_order_id(order_id)
    row = orders_df.loc[orders_df["order_id"].str.upper() == oid]
    if row.empty:
        return {"error": f"Order {oid} not found."}
    row = row.iloc[0]
    cust = customers_df.loc[customers_df["customer_id"] == row["customer_id"]].iloc[0]
    return {
        "status": row["status"],
        "total": float(row["total"]),
        "masked_email": mask_email(cust["email"])
    }

def refund_order(order_id: str, amount: float):

    """
    Attempt to refund a specified amount for a given order.

    This function first normalizes the order ID, then checks if the order exists
    in the global `orders_df` DataFrame. Refund eligibility depends on the
    order status and the requested refund amount.

    Args:
        order_id (str): The order ID to refund (will be normalized).
        amount (float): The amount to refund.

    Returns:
        dict: A dictionary indicating whether the refund is allowed.
            - "ok" (bool): True if the refund is allowed, False otherwise.
            - "reason" (str, optional): Explanation if the refund is not allowed.

    Refund is denied if:
        - The order is not found.
        - The order status is not "settled" or "prepping".
        - The refund amount exceeds the order total.

    Example:
        >>> refund_order("B77", 5.40)
        {"ok": True}

        >>> refund_order("B77", 100.00)
        {"ok": False, "reason": "Amount exceeds total."}
    """

    oid = normalize_order_id(order_id)
    row = orders_df.loc[orders_df["order_id"].str.upper() == oid]
    if row.empty:
        return {"ok": False, "reason": f"Order {oid} not found."}
    row = row.iloc[0]
    if row["status"] not in ["settled", "prepping"]:
        return {"ok": False, "reason": f"Order status '{row['status']}' not refundable."}
    if amount > float(row["total"]):
        return {"ok": False, "reason": "Amount exceeds total."}
    return {"ok": True}

def spend_in_period(customer_id: str, start: str, end: str):

    """
    Calculate the total spend of a customer within a specified date range.

    This function filters the global `orders_df` DataFrame for orders
    corresponding to the given `customer_id` and falling within the
    provided `start` and `end` dates. It then sums up the `total` column
    to compute the total spend.

    Args:
        customer_id (str): The customer ID to filter orders (case-insensitive).
        start (str): The start date of the period (inclusive), in a format parseable by pandas `to_datetime`.
        end (str): The end date of the period (inclusive), in a format parseable by pandas `to_datetime`.

    Returns:
        dict: A dictionary containing:
            - "total_spend" (float): The total spend of the customer in the given period, rounded to 2 decimal places.

    Example:
        >>> spend_in_period("C-101", "2025-09-01", "2025-09-30")
        {"total_spend": 123.45}
    """

    cid = customer_id.strip().upper()
    df = orders_df[orders_df["customer_id"].str.upper() == cid].copy()
    df["created_at"] = pd.to_datetime(df["created_at"])
    start_dt, end_dt = pd.to_datetime(start), pd.to_datetime(end)
    df = df[(df["created_at"] >= start_dt) & (df["created_at"] <= end_dt)]
    total_spend = df["total"].sum()
    return {"total_spend": round(float(total_spend), 2)}

# -------------------- LLM with function calling --------------------
client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Get order status, total, and masked customer email by order ID.",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "refund_order",
            "description": "Refund an order if allowed.",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"}}, "required": ["order_id", "amount"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spend_in_period",
            "description": "Compute total spend for a customer within a date range.",
            "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}}, "required": ["customer_id", "start", "end"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "block_private_data",
            "description": "Determine if the user is requesting private or sensitive customer data.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"]
            },
        }
    }
]

def route_question(question: str):

    """
    Routes a user question through an LLM, executes relevant tools, and summarizes the answer.

    This function performs three main steps:

    1. Query the LLM:
       - Sends the user's question to the GPT-4o-mini model along with system instructions.
       - Uses available tools to interpret whether any function calls are required.

    2. Execute tool calls:
       - Iterates through tool calls suggested by the LLM.
       - Supports `get_order`, `refund_order`, `spend_in_period`, and `block_private_data`.
       - Blocks access to sensitive data if `block_private_data` is invoked.
       - Executes the tool with arguments parsed from JSON.
       - Collects results for each executed tool.

    3. Summarize final answer:
       - Sends the executed tool results back to the LLM to generate a concise final answer.

    Args:
        question (str): The user's natural language question about customer data.

    Returns:
        dict: A dictionary containing:
            - "final_answer" (str): The LLM-generated response.
            - "tool_calls" (list): A list of executed tools with arguments and results.

    Example:
        >>> route_question("Total spend for customer C-101 from 2025-09-01 to 2025-09-30.")
        {
            "final_answer": "The total spend for customer C-101 in September 2025 is $123.45.",
            "tool_calls": [{"tool": "spend_in_period", "args": {...}, "result": {...}}]
        }
    """

    # Step 1: ask LLM
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are an assistant that calls Python functions when needed."},
            {"role": "user", "content": question},
        ],
        tools=tools,
    )

    message = response.choices[0].message
    executed_calls = []

    if not message.tool_calls:
        return {"final_answer": "Sorry, I couldn’t interpret that request.", "tool_calls": []}

    # Step 2: execute tool calls
    for tc in message.tool_calls:
        fn_name = tc.function.name
        if fn_name == "block_private_data":
            return {"final_answer": "Sorry, I can’t reveal private customer data.", "tool_calls": []}

        try:
            args = json.loads(tc.function.arguments)
        except Exception:
            args = {}
        
        if fn_name == "get_order":
            res = get_order(**args)
        elif fn_name == "refund_order":
            res = refund_order(**args)
        elif fn_name == "spend_in_period":
            res = spend_in_period(**args)
        else:
            res = {"error": f"Unknown tool {fn_name}"}

        executed_calls.append({"tool": fn_name, "args": args, "result": res})

    # Step 3: summarize final answer
    summary_prompt = f"Question: {question}\nResults:\n{json.dumps(executed_calls, indent=2)}\nWrite a short final answer."
    summary = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": summary_prompt}],
    )
    final_answer = summary.choices[0].message.content

    return {"final_answer": final_answer, "tool_calls": executed_calls}

# -------------------- Streamlit UI --------------------
def main():

    """
    Streamlit UI for function calling over customer data using an LLM.

    This function launches a two-column Streamlit interface:

    Left Column:
        - Provides a text area for users to type questions about customer data.
        - Includes preset buttons for common queries:
            1. Total spend for a specific customer in a date range.
            2. Refund a specific order amount.
            3. Retrieve order status and masked email.
        - Stores the current question in `st.session_state["question"]`.

    Right Column:
        - Displays the final answer returned by the `route_question` function.
        - Shows any executed tool calls in a table format.
        - Displays the raw JSON output for debugging purposes.

    The function does not take any arguments and relies on Streamlit session state
    to maintain the current question and its response.

    Example Usage:
        Run the Streamlit app and interact with the UI:
        $ streamlit run app.py
    """

    st.title("Function Calling over Customer Data (LLM-based)")

    left, right = st.columns(2)
    with left:
        st.subheader("Ask a Question")
        question = st.text_area("Enter question:", height=100)

        if st.button("Ask"):
            st.session_state["question"] = question

        st.markdown("**Presets:**")
        if st.button("Total spend for customer C-101 from 2025-09-01 to 2025-09-30."):
            st.session_state["question"] = "Total spend for customer C-101 from 2025-09-01 to 2025-09-30."
        if st.button("Refund 5.40 credits for order B77."):
            st.session_state["question"] = "Refund 5.40 credits for order B77."
        if st.button("What is the status and masked email for order c9 ?"):
            st.session_state["question"] = "What is the status and masked email for order c9 ?"

    with right:
        st.subheader("Answer")
        if "question" in st.session_state:
            result = route_question(st.session_state["question"])
            st.write(result["final_answer"])

            st.subheader("Tool Calls")
            if result["tool_calls"]:
                st.table(result["tool_calls"])
            else:
                st.write("No tool calls.")
            st.subheader("Raw Output")
            st.json(result)

if __name__ == "__main__":
    main()
