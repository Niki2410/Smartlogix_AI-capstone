"""
chatbot.py

SmartLogix AI — Customer Support Chatbot
SQL-based RAG + document RAG + multi-agent orchestration using Gemini.
"""

import streamlit as st
import psycopg2
import pandas as pd
import numpy as np
import google.generativeai as genai
import smtplib
from email.mime.text import MIMEText
import json
import re
from dotenv import load_dotenv
import os

load_dotenv()

# ---------- CONFIG ----------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DB_CONFIG = dict(
    host=os.getenv("RDS_HOST"),
    port=os.getenv("RDS_PORT", "5432"),
    dbname=os.getenv("RDS_DB_NAME"),
    user=os.getenv("RDS_USER"),
    password=os.getenv("RDS_PASSWORD"),
)

EMAIL_CONFIG = dict(
    smtp_host="smtp.gmail.com",
    smtp_port=587,
    sender_email=os.getenv("GMAIL_ADDRESS"),
    app_password=os.getenv("GMAIL_APP_PASSWORD"),
)

genai.configure(api_key=GEMINI_API_KEY)
MODEL = genai.GenerativeModel("gemini-flash-lite-latest")
EMBEDDING_MODEL = "models/gemini-embedding-001"

SCHEMA_DESCRIPTION = """
Table: orders
Columns: order_id (text), customer_id (text), product_id (text), quantity (int),
order_date (timestamp), origin_hub (text), origin_city (text), destination_city (text),
destination_state (text), destination_pincode (int), distance_km (float),
package_weight (float), is_fragile (bool), is_hazmat (bool), cold_chain_required (bool),
delivery_priority (text), payment_mode (text), order_value_inr (float),
weather_condition_at_dest (text), assigned_vehicle_id (text), promised_eta_hours (float),
actual_delivery_hours (float), delivery_cost_inr (float), transport_mode (text),
order_status (text), delivery_delay_hours (float), order_day_of_week (text),
order_hour (float), package_volume_cm3 (float), is_weekend (bool)

Table: products
Columns: product_id (text), product_name (text), category (text), sub_category (text),
is_fragile (bool), is_hazmat (bool), requires_cold_chain (bool), stock_qty (int),
avg_rating (float), tags (text), launch_date (timestamp), weight_kg (text),
battery_included (bool), price_currency (text), price_amount (float)

Table: customers
Columns: customer_id (text), customer_name (text), email (text), phone (text),
city (text), state (text), pincode (int), signup_date (timestamp),
customer_segment (text), is_prime_member (bool), lifetime_orders (float),
avg_rating_given (float)

Table: reviews
Columns: review_id (text), order_id (text), product_id (text), customer_id (text),
rating (float), review_title (text), review_text (text), review_date (timestamp),
verified_purchase (bool), helpful_votes (float), delivery_mode_experienced (text),
sentiment_label (text)
"""

FAQ_DOCS = [
    "Standard delivery typically takes 24 hours from when your order is placed, depending on distance and weather conditions.",
    "Express delivery is prioritized and typically arrives within 6 hours, subject to drone availability and weather.",
    "SmartLogix AI uses autonomous drones for lightweight packages (under 5kg) and trucks for heavier shipments, chosen automatically based on your package weight.",
    "If severe weather is detected at your destination, deliveries may be delayed for safety. You will be notified of any weather-related delays.",
    "Cold-chain items (like perishables or medicines) are transported in temperature-controlled compartments to maintain freshness throughout the journey.",
    "Hazardous material (hazmat) items are handled by specially certified vehicles and follow strict safety protocols separate from standard deliveries.",
    "If your package arrives damaged, please contact support within 48 hours with photos of the damage so we can process a replacement or refund.",
    "Refunds for cancelled or undelivered orders are processed within 5-7 business days back to your original payment method.",
    "We accept UPI, credit/debit cards, net banking, and cash on delivery as payment methods.",
    "Prime members receive priority delivery slots, discounted express shipping rates, and free returns on eligible items.",
    "You can track your order status anytime by asking this chatbot for your order status, or by checking your order confirmation email.",
    "Fragile items are packed with extra protective padding and are flagged for careful handling throughout transit.",
    "If a delivery is delayed beyond the promised ETA, you will automatically receive an email notification with an updated estimate.",
    "For any issue not covered here, you can reach our human support team via the contact page, and a representative will assist you.",
]


@st.cache_resource
def build_faq_index():
    embeddings = []
    for doc in FAQ_DOCS:
        result = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=doc,
            task_type="retrieval_document",
        )
        embeddings.append(result["embedding"])
    return np.array(embeddings)


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)


def retrieve_faq_context(user_question: str, top_k: int = 3) -> list:
    faq_embeddings = build_faq_index()
    query_result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=user_question,
        task_type="retrieval_query",
    )
    query_vec = np.array(query_result["embedding"])

    scores = [cosine_similarity(query_vec, doc_vec) for doc_vec in faq_embeddings]
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [FAQ_DOCS[i] for i in top_indices]


def answer_faq(user_question: str) -> str:
    context_chunks = retrieve_faq_context(user_question)
    context_text = "\n".join(f"- {c}" for c in context_chunks)

    prompt = f"""You are a friendly customer support assistant for SmartLogix AI, a logistics/delivery company.
Answer the customer's question using ONLY the FAQ context provided below. Be concise and warm.
If any of the context chunks are relevant to the question (even if not phrased identically), use them
confidently to answer — do not say you lack information just because the wording differs slightly.
Only say you don't have the information if NONE of the context is genuinely relevant.

Customer question: "{user_question}"

Relevant FAQ context:
{context_text}
"""
    response = MODEL.generate_content(prompt)
    return response.text.strip()


def get_conn():
    return psycopg2.connect(**DB_CONFIG)


def get_customer_by_email(email: str):
    conn = get_conn()
    df = pd.read_sql(
        "SELECT * FROM customers WHERE LOWER(TRIM(email)) = LOWER(TRIM(%s))", conn, params=(email,)
    )
    conn.close()
    if df.empty:
        return None
    return df.iloc[0]


def classify_intent(user_question: str) -> str:
    prompt = f"""You are a strict intent classifier for a logistics company's customer support chatbot.
Classify the user's question into exactly ONE of these categories:
- order_status: questions about their own orders, deliveries, ETA, tracking, delivery status, order history, transport mode used
- product_info: questions about a specific product's details, pricing, stock
- product_comparison: questions comparing two or more products against each other
- review_summary: questions asking to summarize customer reviews/feedback/ratings for a product
- product_recommendation: questions asking for product suggestions/recommendations
- faq: general policy questions about delivery times, returns, refunds, payment methods, damaged packages,
  cold chain, hazmat handling, prime membership benefits — NOT tied to a specific order or product
- off_topic: anything NOT related to this company's orders/products/deliveries (general knowledge,
  unrelated topics, "what is AI", jokes, other companies, etc.)

Respond with ONLY the single category word, nothing else.

User question: "{user_question}"
"""
    response = MODEL.generate_content(prompt)
    label = response.text.strip().lower()
    valid = {
        "order_status", "product_info", "product_comparison",
        "review_summary", "product_recommendation", "faq", "off_topic",
    }
    return label if label in valid else "off_topic"


FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke)\b", re.IGNORECASE
)


def generate_sql(user_question: str, customer_id: str, intent: str) -> str:
    if intent == "order_status":
        customer_scoping_note = (
            f"This question is about the customer's OWN orders, so the query MUST include "
            f"\"customer_id = '{customer_id}'\" in the WHERE clause when querying the orders table."
        )
    else:
        customer_scoping_note = (
            "This question is about products/reviews in general, NOT tied to a specific customer, "
            "so you do NOT need to filter by customer_id unless the question explicitly asks about "
            "'my' reviews or 'my' purchases."
        )

    prompt = f"""You are a SQL generation agent for a PostgreSQL database. Given the schema below,
write ONE single read-only SELECT query that answers the user's question.

RULES:
- Only SELECT statements. Never write INSERT, UPDATE, DELETE, DROP, or any other modifying statement.
- {customer_scoping_note}
- When matching text fields like product_name, customer_name, or category based on a name the user typed,
  ALWAYS use ILIKE with wildcards (e.g. WHERE product_name ILIKE '%bookshelf%') instead of an exact match,
  since the user's exact wording may not match the database precisely (extra spaces, different casing, etc.).
- For review_summary questions, query the reviews table (review_text, rating, sentiment_label) joined
  to products on product_id, and limit to a reasonable number of rows (e.g. LIMIT 20) for summarization.
- For product_recommendation questions, prefer ordering by avg_rating DESC and filtering by relevant
  category/tags mentioned in the question.
- Return ONLY the raw SQL query, no explanation, no markdown formatting, no backticks.

Schema:
{SCHEMA_DESCRIPTION}

User question: "{user_question}"
"""
    response = MODEL.generate_content(prompt)
    sql = response.text.strip()
    sql = re.sub(r"^```sql|^```|```$", "", sql, flags=re.MULTILINE).strip()
    return sql


def run_sql_safely(sql: str, customer_id: str, intent: str):
    if FORBIDDEN_SQL.search(sql):
        raise ValueError("Generated query contained a forbidden statement type.")
    if intent == "order_status" and "orders" in sql.lower() and customer_id not in sql:
        raise ValueError("Generated query on orders table was not scoped to the customer.")

    conn = get_conn()
    try:
        df = pd.read_sql(sql, conn)
    finally:
        conn.close()
    return df


def generate_response(user_question: str, result_df: pd.DataFrame, intent: str) -> str:
    if result_df.empty:
        data_summary = "No matching records were found."
    else:
        data_summary = result_df.to_dict(orient="records")

    task_hint = {
        "order_status": "Report on the order/delivery status clearly.",
        "product_info": "Describe the product details clearly.",
        "product_comparison": "Present a clear side-by-side comparison highlighting key differences.",
        "review_summary": "Summarize the overall sentiment and key themes from these reviews in 2-3 sentences, not a list of every review.",
        "product_recommendation": "Recommend the best-fitting product(s) and briefly explain why.",
    }.get(intent, "Answer clearly and concisely.")

    prompt = f"""You are a friendly customer support assistant for SmartLogix AI, a logistics/delivery company.
Answer the customer's question using ONLY the data provided below. Be concise and warm.
{task_hint}
If no data was found, say so politely and suggest they double check their details.
Do not make up any information not present in the data.

Customer question: "{user_question}"

Data:
{json.dumps(data_summary, default=str)}
"""
    response = MODEL.generate_content(prompt)
    return response.text.strip()


def send_delivery_email(to_email: str, subject: str, body: str) -> bool:
    try:
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"] = EMAIL_CONFIG["sender_email"]
        msg["To"] = to_email

        with smtplib.SMTP(EMAIL_CONFIG["smtp_host"], EMAIL_CONFIG["smtp_port"]) as server:
            server.starttls()
            server.login(EMAIL_CONFIG["sender_email"], EMAIL_CONFIG["app_password"])
            server.send_message(msg)
        return True
    except Exception as e:
        st.warning(f"Email could not be sent: {e}")
        return False


st.set_page_config(page_title="SmartLogix AI — Support Chat", page_icon="🚁")

st.markdown("""
    <style>
    .stApp { background: linear-gradient(135deg, #f0f4ff 0%, #e8f0fe 100%); }
    h1 { color: #1a3a6b; }
    .logo-badge { display: inline-flex; align-items: center; gap: 12px; margin-bottom: 10px; }
    .logo-icon {
        width: 48px; height: 48px;
        background: linear-gradient(135deg, #2c5aa0, #1a3a6b);
        border-radius: 12px; display: flex; align-items: center; justify-content: center;
        color: white; font-weight: 800; font-size: 20px; font-family: 'Arial', sans-serif;
        box-shadow: 0 3px 8px rgba(0,0,0,0.2);
    }
    .logo-text { font-size: 30px; font-weight: 800; color: #1a3a6b; font-family: 'Arial', sans-serif; }
    .logo-text span { color: #2c5aa0; }
    </style>
    <div class="logo-badge">
        <div class="logo-icon">SL</div>
        <div class="logo-text">SmartLogix<span> AI</span></div>
    </div>
""", unsafe_allow_html=True)

st.title("Customer Support")

if "customer" not in st.session_state:
    st.session_state.customer = None
if "messages" not in st.session_state:
    st.session_state.messages = []

if st.session_state.customer is None:
    st.subheader("Please log in with your registered email")
    login_email = st.text_input("Email")
    if st.button("Continue"):
        customer = get_customer_by_email(login_email)
        if customer is None:
            st.error("No account found with that email. Please place an order first, or check the email address.")
        else:
            st.session_state.customer = customer
            st.rerun()
    st.stop()

customer = st.session_state.customer
st.success(f"Logged in as {customer['customer_name']} ({customer['email']})")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_question = st.chat_input("Ask about your order, delivery, products, reviews, or our policies...")

if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.write(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            intent = classify_intent(user_question)

            if intent == "off_topic":
                answer = (
                    "I'm SmartLogix AI's support assistant, so I can only help with questions "
                    "about your orders, deliveries, products, reviews, or our policies. Is there "
                    "anything like that I can help you with?"
                )
            elif intent == "faq":
                try:
                    context_chunks = retrieve_faq_context(user_question)
                    with st.expander("🔍 Debug: retrieved FAQ context"):
                        for c in context_chunks:
                            st.write(f"- {c}")
                    answer = answer_faq(user_question)
                except Exception as e:
                    answer = f"Sorry, I ran into an issue looking that up: {e}"
                    st.exception(e)
            else:
                try:
                    sql = generate_sql(user_question, customer["customer_id"], intent)
                    result_df = run_sql_safely(sql, customer["customer_id"], intent)

                    with st.expander("🔍 Debug: generated SQL & results"):
                        st.code(sql, language="sql")
                        st.dataframe(result_df)

                    answer = generate_response(user_question, result_df, intent)

                    if intent == "order_status" and not result_df.empty:
                        email_body = f"Hi {customer['customer_name']},\n\n{answer}\n\n— SmartLogix AI"
                        sent = send_delivery_email(
                            customer["email"],
                            "Your SmartLogix AI Delivery Update",
                            email_body,
                        )
                        if sent:
                            answer += f"\n\n📧 I've also sent this update to {customer['email']}."
                except Exception as e:
                    answer = f"Sorry, I ran into an issue looking that up: {e}"

            st.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})