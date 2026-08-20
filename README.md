# SmartLogix AI — Intelligent Multi-Modal Logistics & Autonomous Delivery Platform

An end-to-end AI-powered logistics platform combining machine learning, computer vision,
route optimization, and an LLM-powered customer support chatbot — deployed on AWS.

## 🚀 Live Demo
- **Order Placement:** http://52.66.121.58:8501
- **Customer Support Chatbot:** http://52.66.121.58:8502

## 📋 Project Overview

SmartLogix AI is a capstone project simulating a next-generation logistics company that uses
autonomous drones and ground vehicles for delivery, backed by AI across every stage of the
pipeline — from order intake to delivery, damage inspection, and customer support.

## 🏗️ Architecture

| Layer | Technology |
|---|---|
| Database | PostgreSQL (AWS RDS) |
| ML Models | scikit-learn (classification, regression) |
| Computer Vision | YOLOv8 (Ultralytics) |
| Route Optimization | Google OR-Tools (VRP) |
| LLM / RAG | Google Gemini API |
| Image Storage | AWS S3 |
| Compute / Hosting | AWS EC2 |
| Frontend | Streamlit |
| Notifications | Gmail SMTP |

## 📦 Project Phases

### Phase 1–2: Data Collection & Engineering
11 real-world-style datasets (orders, products, customers, deliveries, weather, traffic,
fleet vehicles, drone telemetry, reviews, delivery logs, drone damage images) cleaned,
transformed, and loaded into a normalized PostgreSQL schema (13 tables), migrated to AWS RDS.
Drone training images stored in AWS S3.

### Phase 3: Machine Learning
Three trained models:
- **Logistics Mode Classification** — predicts optimal transport mode (drone vs. truck)
- **Delivery ETA Prediction** — regression model predicting delivery time
- **Predictive Maintenance** — classifies vehicle/drone maintenance risk

### Phase 4: Route Optimization
Vehicle Routing Problem (VRP) solved with Google OR-Tools, including:
- Multi-stop route optimization
- Drone battery range constraints
- Payload capacity constraints
- Delivery time-window scheduling

### Phase 5: Computer Vision
YOLOv8 classification model trained to detect 6 drone conditions: Healthy, Broken Propeller,
Frame Damage, Motor Damage, Landing Gear Damage, Battery Damage. Trained on a self-curated
dataset (real + AI-generated images, reviewed for label accuracy).

### Phase 6: LLM + RAG Customer Support Chatbot
Multi-agent chatbot (Google Gemini) covering:
- Order tracking & delivery status
- Product comparison
- Review summarization (from real customer review data)
- Product recommendations
- SQL-based RAG (text-to-SQL against the live database)
- Document-based RAG for company FAQs (embedding + retrieval)
- Off-topic guardrails (refuses non-logistics questions)
- Automated email notifications

### Phase 7: Cloud Deployment
- **AWS RDS** — PostgreSQL database, migrated from local
- **AWS EC2** — both Streamlit apps deployed and publicly accessible
- **AWS S3** — drone training image storage
- **Email notifications** — automated order confirmation + delivery updates via Gmail SMTP

### Phase 8: Dashboards
Operational dashboard covering delivery monitoring, fleet status, drone health, customer
orders, and delivery analytics.

## 🗂️ Repository Structure

```
smartlogix-ai/
├── place_order.py              # Customer order-placement Streamlit app
├── chatbot.py                  # LLM+RAG customer support chatbot
├── migrate_to_rds.py           # Local Postgres -> AWS RDS migration script
├── upload_images_to_s3.py      # Uploads YOLO training images to S3
├── train_sentiment_model.py    # Sentiment analysis model training
├── route_optimization_v2.py    # VRP solver (battery, payload, scheduling constraints)
├── train_yolov8_cls.py         # YOLOv8 drone damage classifier training
├── split_train_val.py          # Train/val dataset splitting utility
├── requirements.txt            # Python dependencies
├── .gitignore                  # Excludes secrets and large files
└── README.md
```

## ⚙️ Setup

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Create a `.env` file (see `.env.example`) with your own credentials:
   - PostgreSQL/RDS connection details
   - Gemini API key
   - Gmail SMTP app password
   - AWS access keys (for S3)
4. Run the apps:
   ```
   streamlit run place_order.py --server.port 8501
   streamlit run chatbot.py --server.port 8502
   ```

## 🔒 Security Note

This repository does **not** include any credentials, API keys, database passwords, or SSH
keys. All secrets are loaded from a local `.env` file (excluded via `.gitignore`). See
`.env.example` for the required variable names.

## 📊 Results Summary

| Model | Metric | Result |
|---|---|---|
| Mode Classification | Accuracy | See project report |
| ETA Prediction | MAE / R² | See project report |
| Predictive Maintenance | Accuracy | See project report |
| YOLOv8 Damage Detection | Top-1 Accuracy | 79.4% |
| Sentiment Analysis | Accuracy | 100%* (*synthetic dataset caveat — see report) |

## 👤 Author

Built as a GUVI/HCL capstone project.
