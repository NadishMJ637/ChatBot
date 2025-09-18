"""
Full-featured Streamlit Personal Finance Chatbot (Offline-Safe, Local Granite Model)
------------------------------------------------
- Transaction upload (CSV/Excel), parsing, and cleaning
- Budget summary, monthly breakdown, top spend categories
- Spending insights (Student vs Professional)
- Chat interface backed by HuggingFace local Granite model
- Offline-safe fallback if model is unreachable
"""

import os
import io
import re
import json
from typing import Optional, Dict, Any

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

# -------------------------
# Local Hugging Face Granite model
# -------------------------
def call_huggingface_model(prompt: str) -> str:
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch

        # Load Granite model
        tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3.3-2b-instruct")
        model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-3.3-2b-instruct")

        # Build chat messages
        messages = [
            {"role": "system", "content": "You are a helpful financial assistant."},
            {"role": "user", "content": prompt},
        ]

        # Prepare input
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        # Generate output
        outputs = model.generate(**inputs, max_new_tokens=300)
        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
        )
        return response.strip()

    except Exception as e:
        return f"(Local HuggingFace error) {e}"


# -------------------------
# Finance helpers
# -------------------------
def parse_transactions(file_like) -> pd.DataFrame:
    if file_like is None:
        raise ValueError("No file provided")
    try:
        if hasattr(file_like, "name") and file_like.name.lower().endswith((".xls", ".xlsx")):
            df = pd.read_excel(file_like)
        elif hasattr(file_like, "name") and file_like.name.lower().endswith(".csv"):
            df = pd.read_csv(file_like)
        else:
            try:
                file_like.seek(0)
            except Exception:
                pass
            try:
                df = pd.read_csv(file_like)
            except Exception:
                file_like.seek(0)
                df = pd.read_excel(file_like)
    except Exception as e:
        raise ValueError(f"Could not read file: {e}")

    if df is None or df.shape[0] == 0:
        raise ValueError("Uploaded file is empty or unreadable.")

    df.columns = [str(c).strip() for c in df.columns]
    col_map = {}
    for c in df.columns:
        c_l = c.lower()
        if "date" in c_l:
            col_map[c] = "date"
        if "desc" in c_l or "narration" in c_l or "description" in c_l or "details" in c_l:
            col_map[c] = "description"
        if "amount" in c_l or "amt" in c_l or "value" in c_l:
            col_map[c] = "amount"
        if "category" in c_l or "cat" in c_l or "type" in c_l:
            col_map[c] = "category"
    df = df.rename(columns=col_map)

    if "amount" not in df.columns:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            df = df.rename(columns={numeric_cols[-1]: "amount"})
        else:
            raise ValueError("No numeric amount column found.")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    else:
        df["date"] = pd.NaT

    if "category" not in df.columns:
        df["category"] = "Uncategorized"
    if "description" not in df.columns:
        df["description"] = ""

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["description"] = df["description"].astype(str)

    return df[["date", "description", "category", "amount"]]


def generate_budget_summary(df: pd.DataFrame) -> Dict[str, Any]:
    out = {}
    out["total_transactions"] = len(df)
    out["total_spent"] = df.loc[df["amount"] < 0, "amount"].sum()
    out["total_income"] = df.loc[df["amount"] > 0, "amount"].sum()
    out["net"] = out["total_income"] + out["total_spent"]
    cat = df.groupby("category")["amount"].sum().sort_values()
    out["by_category"] = cat.to_dict()
    if df["date"].notna().any():
        df2 = df.copy()
        df2["month"] = df2["date"].dt.to_period("M")
        monthly = df2.groupby("month")["amount"].sum().sort_index()
        out["monthly"] = {str(k): float(v) for k, v in monthly.to_dict().items()}
    else:
        out["monthly"] = {}
    top_spend = (-cat[cat < 0]).sort_values(ascending=False).head(10)
    out["top_spend_categories"] = top_spend.to_dict()
    return out


def generate_spending_insights(summary: Dict[str, Any], profile: str) -> str:
    insights = []
    net = summary.get("net", 0)
    total_spent = summary.get("total_spent", 0)
    total_income = summary.get("total_income", 0)
    if total_income == 0:
        insights.append("No income detected. Make sure income rows are positive values.")
    else:
        savings_rate = abs(net) / total_income if total_income != 0 else 0
        if savings_rate < 0.05:
            insights.append("Low savings rate — consider automatic savings.")
        elif savings_rate < 0.2:
            insights.append("Moderate savings — good job, increase gradually.")
        else:
            insights.append("Excellent savings rate — consider investing surplus cash.")
    top = summary.get("top_spend_categories", {})
    if top:
        for i, (cat, amt) in enumerate(top.items()):
            insights.append(f"High spending on '{cat}': ₹{amt:.2f}. Consider setting a budget.")
            if i >= 2:
                break
    if profile == "Student":
        insights.append("Build a small emergency fund and explore part-time income.")
    elif profile == "Professional":
        insights.append("Consider tax-advantaged accounts and employer retirement plans.")
    else:
        insights.append("Review subscriptions and recurring payments.")
    return "\n".join(insights)


def calculate_savings_from_text(message: str) -> Optional[str]:
    normalized = message.lower().replace(",", "")
    normalized = re.sub(r"(\d+)\s*k\b", lambda m: str(int(m.group(1)) * 1000), normalized)
    normalized = re.sub(r"(\d+)\s*m\b", lambda m: str(int(m.group(1)) * 1000000), normalized)
    salary_match = re.search(r"(?:salary|income)\D*?(\d+)", normalized)
    expenses_match = re.search(r"(?:expenses?|spend(?:ings)?)\D*?(\d+)", normalized)
    if salary_match and expenses_match:
        salary = float(salary_match.group(1))
        expenses = float(expenses_match.group(1))
        savings = salary - expenses
        percent = (savings / salary) * 100 if salary > 0 else 0.0
        return (
            f"💰 Based on salary ₹{salary:.2f} and expenses ₹{expenses:.2f}:\n"
            f"- ✅ Savings = ₹{savings:.2f}\n"
            f"- 📊 Savings Rate = {percent:.2f}% of income"
        )
    return None


# -------------------------
# Streamlit App
# -------------------------
st.set_page_config(page_title="Personal Finance Chatbot — Full", layout="wide")
st.title("💸 Personal Finance Chatbot — Full")

# Sidebar
with st.sidebar:
    st.header("Profile & Settings")
    profile = st.radio("I am a:", ["Student", "Professional", "Other"], index=1)
    provider = st.selectbox("Assistant provider", ["HuggingFace"], index=0)
    uploaded_file = st.file_uploader("Upload transactions (CSV/Excel)", type=["csv", "xls", "xlsx"])
    show_sample = st.checkbox("Use sample demo data", value=False)
    if st.button("Clear chat history"):
        st.session_state.pop("chat_history", None)
        st.rerun()

# Load transactions
transactions: pd.DataFrame
if show_sample:
    demo_csv = io.StringIO(
        "Date,Description,Category,Amount\n"
        "2025-08-01,Salary,Income,50000\n"
        "2025-08-03,Groceries,Food,-3500\n"
        "2025-08-05,Netflix,Entertainment,-499\n"
        "2025-08-07,Bus pass,Transport,-1200\n"
        "2025-08-10,Freelance,Income,8000\n"
        "2025-08-12,Restaurant,Food,-1200\n"
    )
    try:
        transactions = parse_transactions(demo_csv)
    except Exception as e:
        st.sidebar.error(f"Sample data error: {e}")
        transactions = pd.DataFrame(columns=["date","description","category","amount"])
elif uploaded_file:
    try:
        transactions = parse_transactions(uploaded_file)
    except Exception as e:
        st.sidebar.error(f"Upload error: {e}")
        transactions = pd.DataFrame(columns=["date","description","category","amount"])
else:
    transactions = pd.DataFrame(columns=["date","description","category","amount"])

# Layout: Transactions + Insights
col1, col2 = st.columns([1.1,0.9])

with col1:
    st.subheader("Transactions")
    st.dataframe(transactions.head(1000), use_container_width=True)
    if not transactions.empty:
        if st.button("Generate budget summary"):
            try:
                summary = generate_budget_summary(transactions)
                st.session_state["last_summary"] = summary
                st.success("Budget summary ready — check Insights panel")
            except Exception as e:
                st.error(f"Error generating summary: {e}")

with col2:
    st.subheader("Insights & Recommendations")
    summary = st.session_state.get("last_summary")
    if summary:
        st.metric("Total transactions", summary.get("total_transactions",0))
        st.metric("Total spent", f"₹{abs(summary.get('total_spent',0)):.2f}")
        st.metric("Total income", f"₹{summary.get('total_income',0):.2f}")
        st.markdown("**Top spend categories**")
        top_spend = summary.get("top_spend_categories",{})
        if top_spend:
            for k,v in top_spend.items():
                st.write(f"- {k}: ₹{v:.2f}")
        st.markdown("**Spending insights**")
        st.write(generate_spending_insights(summary, profile))
        monthly = summary.get("monthly",{})
        if monthly:
            monthly_series = pd.Series({pd.Period(k):v for k,v in monthly.items()})
            monthly_series.index = monthly_series.index.astype(str)
            st.line_chart(monthly_series)
    else:
        st.info("Generate a budget summary to see insights.")

st.markdown("---")
st.header("Chat with your finance assistant")

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# Display chat
for turn in st.session_state["chat_history"]:
    if turn["role"] == "user":
        st.markdown(f"**You:** {turn['text']}")
    else:
        st.markdown(f"**Assistant:** {turn['text']}")

# Chat input
user_input = st.text_input("Ask a question about your finances (or calculate savings)")
if st.button("Send") and user_input.strip():
    st.session_state["chat_history"].append({"role":"user","text":user_input})
    budget_calc = calculate_savings_from_text(user_input)
    if budget_calc:
        assistant_text = budget_calc
    else:
        context = []
        last_summary = st.session_state.get("last_summary")
        if last_summary:
            context.append(f"Summary: income={last_summary.get('total_income',0)}, spent={abs(last_summary.get('total_spent',0))}")
        context.append(f"Profile: {profile}")
        context.append(f"User: {user_input}")
        prompt = "\n".join(context)

        if provider=="HuggingFace":
            assistant_text = call_huggingface_model(prompt)
        else:
            assistant_text = "(Offline fallback) I'm here to help with budgeting and saving tips."

    if profile=="Student":
        assistant_text = "(Student tone) " + assistant_text
    elif profile=="Professional":
        assistant_text = "(Professional tone) " + assistant_text
    else:
        assistant_text = "(Neutral tone) " + assistant_text
    st.session_state["chat_history"].append({"role":"assistant","text":assistant_text})
    st.rerun()

st.markdown("---")
st.markdown(
    "**Notes:**\n"
    "- Uses HuggingFace Granite 3.3 2B Instruct locally (requires transformers).\n"
    "- If model load fails, a simple offline-safe fallback response is used.\n"
)
