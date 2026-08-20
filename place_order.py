

import streamlit as st
import psycopg2
import pandas as pd
import uuid
from datetime import datetime
from dotenv import load_dotenv
import os
import smtplib
from email.mime.text import MIMEText

# ---------- DB CONNECTION ----------
from dotenv import load_dotenv
import os

load_dotenv()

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


def send_confirmation_email(to_email: str, order: dict, customer_name: str) -> bool:
    subject = f"Order Confirmed — {order['order_id']}"
    body = f"""Hi {customer_name},

Your order has been placed successfully!

Order ID: {order['order_id']}
Delivery to: {order['destination_city']}, {order['destination_state']}
Transport mode: {order['transport_mode']}
Priority: {order['delivery_priority']}
Estimated delivery: {order['promised_eta_hours']} hours
Order value: INR {order['order_value_inr']:.2f}

We'll keep you updated on your delivery status. You can also ask our
chatbot anytime for live updates on this order.

Thanks for choosing SmartLogix AI!
"""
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
        st.warning(f"Confirmation email could not be sent: {e}")
        return False

    
DEFAULT_ORIGIN_HUB = "Madurai Central Hub"
DEFAULT_ORIGIN_CITY = "Madurai"


def get_conn():
    return psycopg2.connect(**DB_CONFIG)


@st.cache_data(ttl=60)
def load_customers():
    conn = get_conn()
    df = pd.read_sql(
        "SELECT customer_id, customer_name, email, city, state, pincode FROM customers ORDER BY customer_name",
        conn,
    )
    conn.close()
    return df


@st.cache_data(ttl=60)
def load_products():
    conn = get_conn()
    df = pd.read_sql(
        """SELECT product_id, product_name, category, sub_category,
                  is_fragile, is_hazmat, requires_cold_chain,
                  weight_kg, price_amount, price_currency, stock_qty
           FROM products ORDER BY product_name""",
        conn,
    )
    conn.close()
    return df


def parse_weight_kg(value) -> float:
    if value is None:
        return 1.0
    try:
        return float(str(value).lower().replace("kg", "").strip())
    except (ValueError, TypeError):
        return 1.0


def next_order_id() -> str:
    return f"ORD-{uuid.uuid4().hex[:10].upper()}"


def insert_order(order: dict):
    conn = get_conn()
    cur = conn.cursor()
    columns = ", ".join(order.keys())
    placeholders = ", ".join(["%s"] * len(order))
    query = f"INSERT INTO orders ({columns}) VALUES ({placeholders})"
    cur.execute(query, list(order.values()))
    conn.commit()
    cur.close()
    conn.close()


# ---------- UI ----------
st.set_page_config(page_title="SmartLogix AI — Place an Order", page_icon="📦")
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #f0f4ff 0%, #e8f0fe 100%);
    }
    h1 {
        color: #1a3a6b;
    }
    h3 {
        color: #2c5aa0;
    }
    div[data-testid="stForm"], .stButton>button {
        border-radius: 10px;
    }
    .stButton>button[kind="primary"] {
        background-color: #2c5aa0;
        border: none;
        font-weight: 600;
    }
    .stButton>button[kind="primary"]:hover {
        background-color: #1a3a6b;
    }
    #chatbot-fab-wrapper {
        position: fixed;
        bottom: 30px;
        right: 30px;
        z-index: 9999;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    #chatbot-tooltip {
        background-color: #1a3a6b;
        color: white;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 14px;
        font-weight: 500;
        box-shadow: 0 2px 8px rgba(0,0,0,0.2);
        white-space: nowrap;
    }
    #chatbot-fab {
        width: 60px;
        height: 60px;
        background-color: #2c5aa0;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
        text-decoration: none;
        font-size: 28px;
        transition: transform 0.2s ease;
    }
    #chatbot-fab:hover {
        transform: scale(1.1);
    }
    .logo-badge {
        display: inline-flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 10px;
    }
    .logo-icon {
        width: 48px;
        height: 48px;
        background: linear-gradient(135deg, #2c5aa0, #1a3a6b);
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: 800;
        font-size: 20px;
        font-family: 'Arial', sans-serif;
        box-shadow: 0 3px 8px rgba(0,0,0,0.2);
    }
    .logo-text {
        font-size: 30px;
        font-weight: 800;
        color: #1a3a6b;
        font-family: 'Arial', sans-serif;
    }
    .logo-text span {
        color: #2c5aa0;
    }
    </style>

    <div class="logo-badge">
        <div class="logo-icon">SL</div>
        <div class="logo-text">SmartLogix<span> AI</span></div>
    </div>

    <div id="chatbot-fab-wrapper">
        <div id="chatbot-tooltip">Chat with us 💬</div>
        <a href="http://localhost:8502" target="_blank" id="chatbot-fab" title="Chat with SmartLogix AI support">
            💬
        </a>
    </div>
""", unsafe_allow_html=True)
st.title("📦 Place an Order")

customers_df = load_customers()
products_df = load_products()

st.subheader("1. Customer")
customer_mode = st.radio("Are you an existing customer?", ["Existing customer", "New customer"])

if customer_mode == "Existing customer":
    customer_display = customers_df.apply(
        lambda r: f"{r['customer_name']} ({r['email']}) — {r['city']}, {r['state']}", axis=1
    )
    selected_idx = st.selectbox(
        "Select your account",
        options=range(len(customers_df)),
        format_func=lambda i: customer_display.iloc[i],
    )
    customer_row = customers_df.iloc[selected_idx]
    customer_id = customer_row["customer_id"]
    dest_city = customer_row["city"]
    dest_state = customer_row["state"]
    dest_pincode = int(customer_row["pincode"]) if pd.notna(customer_row["pincode"]) else None
    customer_email = customer_row["email"]

else:
    st.write("Let's get you set up — fill in your details below:")
    new_name = st.text_input("Full name")
    new_email = st.text_input("Email")
    new_phone = st.text_input("Phone number")
    new_city = st.text_input("City")
    new_state = st.text_input("State")
    new_pincode = st.text_input("Pincode")

    if st.button("Create account"):
        if not (new_name and new_email and new_phone and new_city and new_state and new_pincode):
            st.error("Please fill in all fields.")
            st.stop()
        try:
            pincode_val = int(new_pincode)
        except ValueError:
            st.error("Pincode must be a number.")
            st.stop()

        new_customer_id = f"CUST-{uuid.uuid4().hex[:10].upper()}"
        conn = get_conn()
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO customers
               (customer_id, customer_name, email, phone, city, state, pincode,
                signup_date, customer_segment, is_prime_member, lifetime_orders, avg_rating_given)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (
                new_customer_id, new_name, new_email, new_phone, new_city, new_state,
                pincode_val, datetime.now(), "New", False, 0, None,
            ),
        )
        conn.commit()
        cur.close()
        conn.close()

        st.success(f"Account created! Your customer ID is {new_customer_id}")
        st.info("Please select 'Existing customer' above and pick your new account to place an order.")
        st.cache_data.clear()
    st.stop()

st.subheader("2. Product")
product_display = products_df.apply(
    lambda r: f"{r['product_name']} — {r['category']} / {r['sub_category']} ({r['price_currency']} {r['price_amount']:.0f})",
    axis=1,
)
product_idx = st.selectbox(
    "Select a product",
    options=range(len(products_df)),
    format_func=lambda i: product_display.iloc[i],
)
product_row = products_df.iloc[product_idx]

quantity = st.number_input(
    "Quantity", min_value=1,
    max_value=int(product_row["stock_qty"]) if pd.notna(product_row["stock_qty"]) and product_row["stock_qty"] > 0 else 10,
    value=1,
)

st.subheader("3. Delivery preferences")
delivery_priority = st.selectbox("Delivery priority", ["Standard", "Express"])
payment_mode = st.selectbox("Payment mode", ["UPI", "Card", "Cash on Delivery", "Net Banking"])

if st.button("Place Order", type="primary"):
    unit_weight = parse_weight_kg(product_row["weight_kg"])
    package_weight = unit_weight * quantity
    order_value_inr = float(product_row["price_amount"]) * quantity if pd.notna(product_row["price_amount"]) else None

    package_length_cm = 20.0
    package_width_cm = 15.0
    package_height_cm = 10.0 * min(quantity, 5)
    package_volume_cm3 = package_length_cm * package_width_cm * package_height_cm

    transport_mode = "Drone" if package_weight <= 5 else "Truck"
    promised_eta_hours = 6.0 if delivery_priority == "Express" else 24.0

    now = datetime.now()

    order = {
        "order_id": next_order_id(),
        "customer_id": customer_id,
        "product_id": product_row["product_id"],
        "quantity": int(quantity),
        "order_date": now,
        "origin_hub": DEFAULT_ORIGIN_HUB,
        "origin_city": DEFAULT_ORIGIN_CITY,
        "destination_city": dest_city,
        "destination_state": dest_state,
        "destination_pincode": dest_pincode,
        "package_weight": package_weight,
        "is_fragile": bool(product_row["is_fragile"]) if pd.notna(product_row["is_fragile"]) else False,
        "is_hazmat": bool(product_row["is_hazmat"]) if pd.notna(product_row["is_hazmat"]) else False,
        "cold_chain_required": bool(product_row["requires_cold_chain"]) if pd.notna(product_row["requires_cold_chain"]) else False,
        "delivery_priority": delivery_priority,
        "payment_mode": payment_mode,
        "order_value_inr": order_value_inr,
        "transport_mode": transport_mode,
        "order_status": "Placed",
        "package_length_cm": package_length_cm,
        "package_width_cm": package_width_cm,
        "package_height_cm": package_height_cm,
        "package_volume_cm3": package_volume_cm3,
        "promised_eta_hours": promised_eta_hours,
        "order_day_of_week": now.strftime("%A"),
        "order_hour": float(now.hour),
        "is_weekend": now.weekday() >= 5,
    }
    try:
        insert_order(order)
        st.success(f"Order placed! Your order ID is **{order['order_id']}**")

        email_sent = send_confirmation_email(customer_email, order, customer_row["customer_name"])
        if email_sent:
            st.info(f"📧 A confirmation email has been sent to {customer_email}.")

        st.json({k: str(v) for k, v in order.items()})
    except Exception as e:
        st.warning(f"Confirmation email could not be sent: {e}")
        return False

  