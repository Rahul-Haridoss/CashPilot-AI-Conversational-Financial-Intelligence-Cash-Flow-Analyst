import os
import json
import numpy as np
import pandas as pd
import streamlit as st
from groq import Groq

st.set_page_config(page_title="CashPilot AI | Financial Copilot", page_icon="📊", layout="wide")

@st.cache_data
def load_and_clean_data(data_dir):
    files = {
        "customers": "customers.csv",
        "invoices": "invoices.csv",
        "invoice_receipts": "invoice_receipts.csv",
        "vendors": "vendors.csv",
        "bills": "bills.csv",
        "bill_payments": "bill_payments.csv",
        "cash_movements": "cash_movements.csv",
        "opening_balance": "opening_balance.csv",
    }
    dfs = {name: pd.read_csv(os.path.join(data_dir, fname)) for name, fname in files.items()}
    for name, df in dfs.items():
        for col in df.columns:
            if "date" in col.lower():
                df[col] = pd.to_datetime(df[col])
            if any(k in col.lower() for k in ["amount_inr", "opening_cash_inr", "days"]):
                df[col] = pd.to_numeric(df[col], errors="coerce")
    return dfs

def get_receivables_as_of(clean_dfs, as_of_date):
    as_of = pd.to_datetime(as_of_date)
    inv = clean_dfs["invoices"][clean_dfs["invoices"]["invoice_date"] <= as_of].copy()
    rec = clean_dfs["invoice_receipts"][clean_dfs["invoice_receipts"]["receipt_date"] <= as_of]
    rec_grouped = rec.groupby("invoice_id", as_index=False)["amount_inr"].sum().rename(columns={"amount_inr": "amount_collected_inr"})
    ar = inv.merge(rec_grouped, on="invoice_id", how="left")
    ar["amount_collected_inr"] = ar["amount_collected_inr"].fillna(0.0)
    ar["outstanding_inr"] = (ar["amount_inr"] - ar["amount_collected_inr"]).round(2)
    ar["days_overdue"] = np.where(ar["outstanding_inr"] > 0, (as_of - ar["due_date"]).dt.days, 0)
    ar["is_overdue"] = (ar["outstanding_inr"] > 0) & (ar["days_overdue"] > 0)
    bins = [-np.inf, 0, 30, 60, 90, np.inf]
    labels = ["Not Due", "1-30 Days", "31-60 Days", "61-90 Days", "90+ Days"]
    ar["aging_bucket"] = pd.cut(ar["days_overdue"], bins=bins, labels=labels)
    return ar.merge(clean_dfs["customers"], on="customer_id", how="left")

def get_financial_summary(clean_dfs, start_date="2024-11-01", end_date="2026-10-31"):
    start, end = pd.to_datetime(start_date), pd.to_datetime(end_date)
    base_open = float(clean_dfs["opening_balance"].iloc[0]["opening_cash_inr"])
    base_date = pd.to_datetime(clean_dfs["opening_balance"].iloc[0]["as_of_date"])

    def net_cash_delta(d_from, d_to):
        rec = clean_dfs["invoice_receipts"][(clean_dfs["invoice_receipts"]["receipt_date"] > d_from) & (clean_dfs["invoice_receipts"]["receipt_date"] <= d_to)]["amount_inr"].sum()
        pmt = clean_dfs["bill_payments"][(clean_dfs["bill_payments"]["payment_date"] > d_from) & (clean_dfs["bill_payments"]["payment_date"] <= d_to)]["amount_inr"].sum()
        mov = clean_dfs["cash_movements"][(clean_dfs["cash_movements"]["movement_date"] > d_from) & (clean_dfs["cash_movements"]["movement_date"] <= d_to)]
        mov_net = np.where(mov["direction"] == "IN", mov["amount_inr"], -mov["amount_inr"]).sum()
        return rec - pmt + mov_net

    opening_cash = base_open + (net_cash_delta(base_date, start - pd.Timedelta(days=1)) if start > base_date + pd.Timedelta(days=1) else 0.0)

    inv = clean_dfs["invoices"][(clean_dfs["invoices"]["invoice_date"] >= start) & (clean_dfs["invoices"]["invoice_date"] <= end)]
    bills = clean_dfs["bills"][(clean_dfs["bills"]["bill_date"] >= start) & (clean_dfs["bills"]["bill_date"] <= end)]
    rec = clean_dfs["invoice_receipts"][(clean_dfs["invoice_receipts"]["receipt_date"] >= start) & (clean_dfs["invoice_receipts"]["receipt_date"] <= end)]
    pmt = clean_dfs["bill_payments"][(clean_dfs["bill_payments"]["payment_date"] >= start) & (clean_dfs["bill_payments"]["payment_date"] <= end)]
    mov = clean_dfs["cash_movements"][(clean_dfs["cash_movements"]["movement_date"] >= start) & (clean_dfs["cash_movements"]["movement_date"] <= end)].copy()
    mov["signed_inr"] = np.where(mov["direction"] == "IN", mov["amount_inr"], -mov["amount_inr"])

    invoiced_rev = inv["amount_inr"].sum()
    billed_exp = bills["amount_inr"].sum()
    direct_opex = mov[mov["profit_treatment"] == "operating_expense"]["amount_inr"].sum()
    op_profit = invoiced_rev - billed_exp - direct_opex

    cash_in = rec["amount_inr"].sum()
    cash_out_sup = pmt["amount_inr"].sum()
    other_op_cash = mov[mov["profit_treatment"].isin(["operating_expense", "other_cash"])]["signed_inr"].sum()

    ocf = cash_in - cash_out_sup + other_op_cash
    icf = mov[mov["profit_treatment"] == "investing"]["signed_inr"].sum()
    fcf = mov[mov["profit_treatment"] == "financing"]["signed_inr"].sum()
    net_change = ocf + icf + fcf

    return {
        "period": f"{start_date} to {end_date}",
        "opening_cash_inr": round(opening_cash, 2),
        "invoiced_revenue_inr": round(invoiced_rev, 2),
        "billed_expenses_inr": round(billed_exp, 2),
        "direct_opex_cash_inr": round(direct_opex, 2),
        "simplified_operating_profit_inr": round(op_profit, 2),
        "cash_collected_inr": round(cash_in, 2),
        "cash_paid_suppliers_inr": round(cash_out_sup, 2),
        "operating_cash_flow_inr": round(ocf, 2),
        "investing_cash_flow_inr": round(icf, 2),
        "financing_cash_flow_inr": round(fcf, 2),
        "net_cash_change_inr": round(net_change, 2),
        "closing_cash_inr": round(opening_cash + net_change, 2),
    }

def analyze_top_overdue(clean_dfs, as_of_date="2026-10-31", top_n=5, region=None):
    ar = get_receivables_as_of(clean_dfs, as_of_date)
    overdue = ar[ar["is_overdue"]].copy()
    if region:
        overdue = overdue[overdue["region"].str.lower() == region.lower()]
    if overdue.empty:
        return {"status": "no_data", "message": f"No overdue receivables as of {as_of_date}."}
    grouped = (
        overdue.groupby(["customer_id", "customer_name", "region", "risk_band"], as_index=False)
        .agg(overdue_invoices=("invoice_id", "count"), total_overdue_inr=("outstanding_inr", "sum"), max_days_overdue=("days_overdue", "max"))
        .sort_values("total_overdue_inr", ascending=False)
        .head(int(top_n))
    )
    grouped["total_overdue_inr"] = grouped["total_overdue_inr"].round(2)
    return {
        "as_of_date": as_of_date,
        "total_overdue_inr": round(float(overdue["outstanding_inr"].sum()), 2),
        "top_customers": grouped.to_dict(orient="records"),
    }

def analyze_monthly_collections(clean_dfs, start_date="2026-08-01", end_date="2026-10-31"):
    start, end = pd.to_datetime(start_date), pd.to_datetime(end_date)
    rec = clean_dfs["invoice_receipts"][(clean_dfs["invoice_receipts"]["receipt_date"] >= start) & (clean_dfs["invoice_receipts"]["receipt_date"] <= end)].copy()
    inv = clean_dfs["invoices"][(clean_dfs["invoices"]["invoice_date"] >= start) & (clean_dfs["invoices"]["invoice_date"] <= end)].copy()
    rec["month"] = rec["receipt_date"].dt.to_period("M").astype(str)
    inv["month"] = inv["invoice_date"].dt.to_period("M").astype(str)
    m_rec = rec.groupby("month", as_index=False)["amount_inr"].sum().rename(columns={"amount_inr": "collections_inr"})
    m_inv = inv.groupby("month", as_index=False)["amount_inr"].sum().rename(columns={"amount_inr": "invoiced_revenue_inr"})
    merged = pd.merge(m_inv, m_rec, on="month", how="outer").fillna(0.0).sort_values("month")
    merged["collection_gap_inr"] = (merged["invoiced_revenue_inr"] - merged["collections_inr"]).round(2)
    return {
        "period": f"{start_date} to {end_date}",
        "total_collections_inr": round(float(merged["collections_inr"].sum()), 2),
        "total_invoiced_inr": round(float(merged["invoiced_revenue_inr"].sum()), 2),
        "monthly_breakdown": merged.round(2).to_dict(orient="records"),
    }

def ask_cashpilot(user_query, clean_dfs, client, model="openai/gpt-oss-120b"):
    min_d, max_d = "2024-11-01", "2026-10-31"
    ctx = st.session_state.last_context
    hist = st.session_state.chat_history[-4:]

    sys_nlu = f"""
    You are the NLU router for CashPilot AI. Dataset range: {min_d} to {max_d}.
    Previous query context: {json.dumps(ctx)}
    Return strictly JSON:
    {{
      "intent": "financial_summary" | "overdue_customers" | "monthly_collections" | "clarify" | "out_of_scope",
      "start_date": "YYYY-MM-DD",
      "end_date": "YYYY-MM-DD",
      "as_of_date": "YYYY-MM-DD",
      "top_n": 5,
      "region": null,
      "clarification_question": "Ask concisely if intent is clarify or out_of_scope"
    }}
    Rules: 'last three months' = 2026-08-01 to 2026-10-31. If predicting future dates beyond {max_d}, set intent='out_of_scope'.
    """
    nlu_msgs = [{"role": "system", "content": sys_nlu}] + [{"role": m["role"], "content": m["content"]} for m in hist] + [{"role": "user", "content": user_query}]
    nlu_res = client.chat.completions.create(model=model, messages=nlu_msgs, response_format={"type": "json_object"}, temperature=0.0)
    parsed = json.loads(nlu_res.choices[0].message.content)

    intent = parsed.get("intent")
    if intent in ["clarify", "out_of_scope"]:
        msg = parsed.get("clarification_question") or "Please specify the financial metric and period (Nov 2024 - Oct 2026)."
        return msg, None, parsed

    s_date = parsed.get("start_date", min_d)
    e_date = parsed.get("end_date", max_d)
    as_of = parsed.get("as_of_date", max_d)
    if e_date < min_d or s_date > max_d:
        return f"Requested dates ({s_date} to {e_date}) are outside the available ledger period ({min_d} to {max_d}).", None, parsed

    st.session_state.last_context = {"start_date": s_date, "end_date": e_date, "as_of_date": as_of}

    if intent == "overdue_customers":
        evidence = analyze_top_overdue(clean_dfs, as_of, parsed.get("top_n", 5), parsed.get("region"))
    elif intent == "monthly_collections":
        evidence = analyze_monthly_collections(clean_dfs, s_date, e_date)
    else:
        evidence = get_financial_summary(clean_dfs, s_date, e_date)
        ar_snap = get_receivables_as_of(clean_dfs, e_date)
        evidence["ending_uncollected_ar_inr"] = round(float(ar_snap["outstanding_inr"].sum()), 2)

    sys_ans = "You are CashPilot AI. Explain the verified JSON figures clearly for management. Cite exact INR amounts and dates. Do NOT invent numbers or confuse correlation with causation."
    ans_res = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": sys_ans},
            {"role": "user", "content": f"Question: {user_query}\n\nVerified Pandas Output:\n{json.dumps(evidence, indent=2)}"},
        ],
        temperature=0.1,
    )
    return ans_res.choices[0].message.content, evidence, parsed

st.title("📊 CashPilot AI — Financial Performance & Cash-Flow Copilot")

with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Groq API Key", value=os.environ.get("GROQ_API_KEY", ""), type="password")
    data_dir = st.text_input("CSV Folder Path", value="./data")
    if st.button("🔄 Reset Conversation Memory"):
        st.session_state.chat_history = []
        st.session_state.last_context = {"start_date": "2024-11-01", "end_date": "2026-10-31", "as_of_date": "2026-10-31"}
        st.rerun()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_context" not in st.session_state:
    st.session_state.last_context = {"start_date": "2024-11-01", "end_date": "2026-10-31", "as_of_date": "2026-10-31"}

try:
    clean_dfs = load_and_clean_data(data_dir)
except Exception as e:
    st.error(f"Could not load CSVs from `{data_dir}`: {e}")
    st.stop()

full_sum = get_financial_summary(clean_dfs)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Invoiced Revenue", f"₹{full_sum['invoiced_revenue_inr']/1e7:.2f} Cr")
c2.metric("Simplified Op. Profit", f"₹{full_sum['simplified_operating_profit_inr']/1e7:.2f} Cr")
c3.metric("Operating Cash Flow", f"₹{full_sum['operating_cash_flow_inr']/1e5:.2f} L")
c4.metric("Closing Cash (Oct 2026)", f"₹{full_sum['closing_cash_inr']/1e5:.2f} L", delta=f"₹{full_sum['net_cash_change_inr']/1e5:.2f} L vs Open")

tab_chat, tab_trends, tab_report, tab_data = st.tabs([
    "💬 Ask CashPilot AI", "📈 KPI & Timeline Trends", "📑 Executive Report & Export", "🗂️ Source CSV Explorer"
])

with tab_chat:
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("evidence"):
                with st.expander("🔍 Inspect Verified Pandas Calculations"):
                    st.json(msg["evidence"])

    user_q = st.chat_input("Ask a financial question (e.g., 'Which customers have the largest overdue balances?')")
    if user_q:
        if not api_key:
            st.warning("Please enter your Groq API Key in the sidebar.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": user_q})
            with st.chat_message("user"):
                st.markdown(user_q)
            with st.chat_message("assistant"):
                with st.spinner("Running Pandas verification & generating grounded answer..."):
                    try:
                        client = Groq(api_key=api_key)
                        ans, ev, parsed = ask_cashpilot(user_q, clean_dfs, client)
                        st.markdown(ans)
                        if ev:
                            with st.expander("🔍 Inspect Verified Pandas Calculations"):
                                st.json(ev)
                        st.session_state.chat_history.append({"role": "assistant", "content": ans, "evidence": ev})
                    except Exception as err:
                        st.error(f"API / Execution Error: {err}")

with tab_trends:
    st.subheader("Monthly Invoiced Revenue vs. Cash Collections (Nov 2024 – Oct 2026)")
    m_data = analyze_monthly_collections(clean_dfs, "2024-11-01", "2026-10-31")["monthly_breakdown"]
    m_df = pd.DataFrame(m_data).set_index("month")
    st.line_chart(m_df[["invoiced_revenue_inr", "collections_inr"]])
    st.dataframe(m_df, use_container_width=True)

with tab_report:
    st.subheader("Automated Management Summary & Download")
    overdue_top = analyze_top_overdue(clean_dfs, "2026-10-31", top_n=5)
    st.json(full_sum)
    if st.button("✨ Generate AI Executive Report"):
        if not api_key:
            st.warning("Enter your Groq API key in the sidebar first.")
        else:
            client = Groq(api_key=api_key)
            prompt = f"Write a concise executive financial report with Risks and Next Investigations based strictly on: {json.dumps({'summary': full_sum, 'top_overdue': overdue_top})}"
            rep = client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role": "user", "content": prompt}], temperature=0.1).choices[0].message.content
            st.session_state.exec_report = rep
    if "exec_report" in st.session_state:
        st.markdown(st.session_state.exec_report)
        st.download_button("⬇️ Download Executive Report (.md)", st.session_state.exec_report, file_name="CashPilot_Executive_Report.md")

with tab_data:
    st.subheader("Inspect Source CSV Datasets")
    choice = st.selectbox("Select Ledger Table", list(clean_dfs.keys()))
    st.dataframe(clean_dfs[choice], use_container_width=True)
