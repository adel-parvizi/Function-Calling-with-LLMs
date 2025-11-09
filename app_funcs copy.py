"""
Streamlit App — Task 2: Function Calling over Customer Data (LLM-driven)
"""

import streamlit as st
import pandas as pd
import json
from datetime import datetime
from openai import OpenAI
import os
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
    """Normalize order id like 'c9' -> 'C9'"""
    return oid.strip().upper()

# -------------------- Core functions --------------------
def get_order(order_id: str):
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
    cid = customer_id.strip().upper()
    df = orders_df[orders_df["customer_id"].str.upper() == cid].copy()
    df["created_at"] = pd.to_datetime(df["created_at"])
    start_dt, end_dt = pd.to_datetime(start), pd.to_datetime(end)
    df = df[(df["created_at"] >= start_dt) & (df["created_at"] <= end_dt)]
    total_spend = df["total"].sum()
    return {"total_spend": round(float(total_spend), 2)}

# -------------------- LLM with function calling --------------------
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Get order status, total, and masked customer email by order ID.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "refund_order",
            "description": "Refund an order if allowed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount": {"type": "number"},
                },
                "required": ["order_id", "amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spend_in_period",
            "description": "Compute total spend for a customer within a date range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"},
                    "start": {"type": "string"},
                    "end": {"type": "string"},
                },
                "required": ["customer_id", "start", "end"],
            },
        },
    },
]

def route_question(question: str):
    """Main function that routes user question through the LLM and executes tools."""
    if any(x in question.lower() for x in ["all emails", "list customers", "show emails", "private data"]):
        return {"final_answer": "Sorry, I can’t reveal private customer data.", "tool_calls": []}

    # Step 1: Ask LLM which function to call
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are an assistant that calls Python functions when needed."},
            {"role": "user", "content": question},
        ],
        tools=tools,
    )

    tool_calls = []
    executed_calls = []
    message = response.choices[0].message

    if not message.tool_calls:
        return {"final_answer": "Sorry, I couldn’t interpret that request.", "tool_calls": []}

    # Step 2: Execute each function call
    for tc in message.tool_calls:
        fn_name = tc.function.name
        args = json.loads(tc.function.arguments)
        if fn_name == "get_order":
            res = get_order(**args)
        elif fn_name == "refund_order":
            res = refund_order(**args)
        elif fn_name == "spend_in_period":
            res = spend_in_period(**args)
        else:
            res = {"error": f"Unknown tool {fn_name}"}
        executed_calls.append({"tool": fn_name, "args": args, "result": res})

    # Step 3: Summarize final answer
    summary_prompt = f"Question: {question}\nResults:\n{json.dumps(executed_calls, indent=2)}\nWrite a short final answer."
    summary = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": summary_prompt}],
    )
    final_answer = summary.choices[0].message.content

    return {"final_answer": final_answer, "tool_calls": executed_calls}

# -------------------- Streamlit UI --------------------
def main():
    st.title("🧠 Function Calling over Customer Data (LLM-based)")

    left, right = st.columns(2)
    with left:
        st.subheader("Ask a Question")
        question = st.text_area("Enter question:", height=100)

        if st.button("Ask"):
            st.session_state["question"] = question

        st.markdown("**Presets:**")
        if st.button("Preset 1: Total spend for customer C-101 from 2025-09-01 to 2025-09-30."):
            st.session_state["question"] = "Total spend for customer C-101 from 2025-09-01 to 2025-09-30."
        if st.button("Preset 2: Refund 5.40 credits for order B77."):
            st.session_state["question"] = "Refund 5.40 credits for order B77."
        if st.button("Preset 3: What is the status and masked email for order c9 ?"):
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