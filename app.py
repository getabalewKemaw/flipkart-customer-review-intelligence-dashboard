import gradio as gr
import pickle
import re
import nltk
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
import numpy as np
from datetime import datetime

# --- 1. SESSION STATE ---
session_history = []

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

class ModelManager:
    _resources = None
    @classmethod
    def get_resources(cls):
        if cls._resources is None:
            try:
                with open('sentiment_model.pkl', 'rb') as f: m = pickle.load(f)
                with open('tfidf_vectorizer.pkl', 'rb') as f: v = pickle.load(f)
                with open('label_encoder.pkl', 'rb') as f: e = pickle.load(f)
                cls._resources = {'model': m, 'vec': v, 'enc': e}
            except Exception:
                return None
        return cls._resources

def clean_input_text(text):
    if not isinstance(text, str): return ""
    t = text.lower()
    t = re.sub(r'[^a-z\\s]', ' ', t)
    sentiment_whitelist = {'not', 'no', 'never', 'bad', 'worst', 'poor', 'good', 'great', 'waste'}
    stops = set(stopwords.words('english')) - sentiment_whitelist
    return ' '.join([w for w in t.split() if w not in stops])

def process_review(review):
    if not review.strip(): return "N/A", "0%", "Please enter text"
    res = ModelManager.get_resources()
    if not res: return "ERROR", "0%", "Model missing"

    cleaned = clean_input_text(review)
    vec_data = res['vec'].transform([cleaned])
    probs = res['model'].predict_proba(vec_data)[0]
    pred_idx = np.argmax(probs)
    sentiment = res['enc'].inverse_transform([pred_idx])[0].upper()
    confidence = f"{round(probs[pred_idx] * 100, 2)}%"

    issue_map = {'quality': 'Product Quality', 'money': 'Pricing/Value', 'price': 'Pricing/Value', 'working': 'Functionality', 'delivery': 'Logistics', 'service': 'Customer Service', 'amazing': 'Excellence', 'fast': 'Logistics', 'best': 'Quality'}
    tags = [tag for key, tag in issue_map.items() if key in cleaned]
    main_tag = tags[0] if tags else "General"

    session_history.append({
        'Sentiment': sentiment,
        'Category': main_tag,
        'Text': cleaned,
        'Timestamp': datetime.now()
    })
    return sentiment, confidence, main_tag

def get_insights():
    if not session_history:
        return "# No Data Available\\nPlease process reviews first."
    
    df_h = pd.DataFrame(session_history)
    pos_df = df_h[df_h['Sentiment'] == 'POSITIVE']
    neg_df = df_h[df_h['Sentiment'] == 'NEGATIVE']
    
    top_love = pos_df['Category'].mode().iloc[0] if not pos_df.empty else "No positive data yet"
    top_hate = neg_df['Category'].mode().iloc[0] if not neg_df.empty else "No negative data yet"
    
    nss = ((len(pos_df) - len(neg_df)) / len(df_h)) * 100 if len(df_h) > 0 else 0
    
    md = f"""
    ###  Flipkart Strategic Intelligence Report
    
    ####  **What Customers LOVE (Positive Drivers)**
    *   **Primary Strength:** {top_love}
    *   *Strategic Advice:* Customers are praising **{top_love}**. The team should focus on maintaining this high standard to build brand loyalty and positive word-of-mouth.
    
    ####  **What Customers HATE (Critical Pain Points)**
    *   **Primary Friction:** {top_hate}
    *   *Urgent Action Required:* Customer dissatisfaction is heavily linked to **{top_hate}**. Prioritize resource allocation here to improve customer retention and reduce return rates.
    
    --- 
    **Session Net Sentiment Score (NSS): {round(nss, 1)}**
    """
    return md

def get_session_stats():
    if not session_history:
        return None, "# No Data", "No reviews yet."
    df_h = pd.DataFrame(session_history)
    fig, ax = plt.subplots(figsize=(10, 4))
    df_h['pos_flag'] = (df_h['Sentiment'] == 'POSITIVE').astype(int)
    df_h['running_satisfaction'] = df_h['pos_flag'].expanding().mean() * 100
    plt.plot(df_h.index + 1, df_h['running_satisfaction'], marker='o', color='#2874f0', linewidth=2)
    plt.title("Flipkart Customer Satisfaction Trend (Live Session)")
    plt.xlabel("Review Sequence"); plt.ylabel("Positivity %"); plt.ylim(-5, 105); plt.grid(True, alpha=0.3)
    
    pos_c = sum(df_h['Sentiment'] == 'POSITIVE')
    neg_c = sum(df_h['Sentiment'] == 'NEGATIVE')
    health_val = round(((pos_c - neg_c) / len(df_h)) * 100, 1)
    status = "🟢 HEALTHY" if health_val > 40 else "🟡 MONITOR" if health_val > 0 else "🔴 CRITICAL"
    health_md = f"# Product Health Score: {health_val}\\n## Status: {status}\\n**Current Session Total:** {len(df_h)} reviews"
    
    return fig, health_md, get_insights()

def get_analysis_dashboard():
    if not session_history:
        return pd.DataFrame(columns=['Sentiment', 'Count']), plt.figure()
    df_h = pd.DataFrame(session_history)
    counts = df_h['Sentiment'].value_counts().reset_index()
    counts.columns = ['Sentiment Status', 'Number of People']
    fig, ax = plt.subplots(figsize=(6, 4))
    color_map = {'POSITIVE': '#2ecc71', 'NEGATIVE': '#e74c3c', 'NEUTRAL': '#f1c40f'}
    ax.pie(counts['Number of People'], labels=counts['Sentiment Status'], autopct='%1.1f%%', 
           colors=[color_map.get(x, '#95a5a6') for x in counts['Sentiment Status']], startangle=140)
    ax.set_title("Total Session Distribution Mix")
    return counts, fig

with gr.Blocks(theme=gr.themes.Soft()) as app:
    gr.Markdown("# 🛒 Flipkart Customer Experience Intelligence (CX) Hub")
    gr.Markdown("*Real-time Business Intelligence for Product Management Teams*")
    
    with gr.Tab("📥 Feedback Entry"):
        rev_input = gr.Textbox(label="Review Text", placeholder="Paste Flipkart customer review here...")
        with gr.Row():
            s_lab = gr.Label(label="Sentiment Output"); c_txt = gr.Textbox(label="Confidence Score"); i_txt = gr.Textbox(label="Issue Category")
        gr.Button("Process & Record").click(process_review, rev_input, [s_lab, c_txt, i_txt])

    with gr.Tab("📈 Satisfaction Trend"):
        tr_btn = gr.Button("Refresh Trend View"); tr_plot = gr.Plot(); tr_btn.click(lambda: get_session_stats()[0], outputs=tr_plot)

    with gr.Tab("🏥 Health Score"):
        he_btn = gr.Button("Refresh Health Metrics"); he_out = gr.Markdown(); he_btn.click(lambda: get_session_stats()[1], outputs=he_out)

    with gr.Tab("💡 Strategic Insights"):
        in_btn = gr.Button("Generate Love/Hate Analysis"); in_out = gr.Markdown(); in_btn.click(lambda: get_session_stats()[2], outputs=in_out)

    with gr.Tab("📊 Session Analysis"):
        an_btn = gr.Button("Show Distribution Mix"); an_df = gr.DataFrame(); an_plt = gr.Plot(); an_btn.click(get_analysis_dashboard, outputs=[an_df, an_plt])

app.launch(share=True)