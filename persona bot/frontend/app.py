import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Persona Chatbot", page_icon="🤖", layout="wide")

# -----------------------------
# Sidebar
# -----------------------------

with st.sidebar:
    st.header("App Controls")
    selected_option = st.selectbox(
        "Choose a data view:",
        ("Overview")
    )
    data_points = st.slider("Number of data points", 10, 100, 50)
    show_raw_data = st.checkbox("Show raw data")

# Main content area
if selected_option == "Overview":

    # Create some dummy data
    data = pd.DataFrame(
        np.random.rand(data_points, 3),
        columns=['A', 'B', 'C']
    )

    # Display metrics in columns
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Items", data_points * 2)
    with col2:
        st.metric("Average Value", f"{data['A'].mean():.2f}")
    with col3:
        st.metric("Max Value", f"{data['B'].max():.2f}")
    st.line_chart(data)

    if show_raw_data:
        st.subheader("Raw Data")
        st.dataframe(data)

st.markdown("---")



# -----------------------------
# Dark theme CSS
# -----------------------------
st.markdown(
    """
    <style>
    body {
        background-color: #0E1117;
        color: #F0F2F6;
    }
    .stApp {
        background-color: rgba(30, 30, 30, 0.9);
        padding: 2rem;
        border-radius: 10px;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #00FF9F;
        text-shadow: 1px 1px 2px #000;
    }
    .stButton>button {
        background-color: #00FF9F;
        color: #000;
        font-weight: bold;
        border-radius: 8px;
        padding: 0.5rem 1rem;
    }
    .stSlider>div>div>div>div {
        color: #00FF9F;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Header
# -----------------------------
st.markdown(
    """
    <div style='text-align:center;'>
        <h1>🤖 Persona Chatbot Dashboard</h1>
        <p style='font-size:18px; color:#00CFFF'>Ask questions and evaluate chatbot responses with your CSV personality!</p>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Tabs
# -----------------------------
tab1, tab2 = st.tabs(["💬 Chat with Persona", "📊 Evaluate Accuracy"])

# -----------------------------
# Tab 1: Chat
# -----------------------------
with tab1:
    st.subheader("Ask a question to the chatbot")
    user_input = st.text_input("Your question:", placeholder="Type your question here...")

    if st.button("Send", key="chat_button"):
        if user_input:
            with st.spinner("Getting response..."):
                try:
                    response = requests.post("http://127.0.0.1:8000/ask", json={"question": user_input})
                    if response.status_code == 200:
                        data = response.json()

                        # Display chatbot response
                        st.markdown(
                            f"""
                            <div style='background-color:#1E1E1E; padding:10px; border-radius:10px;'>
                                <b style='color:#00FF9F;'>Answer:</b> {data['answer']}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        # ✅ Display source documents (added back)
                        with st.expander("📚 Source Documents"):
                            if "sources" in data and data["sources"]:
                                for i, src in enumerate(data["sources"], 1):
                                    st.markdown(f"**Source {i}:**")
                                    st.text(src[:700] + "...")
                            else:
                                st.info("No source documents available for this response.")
                    else:
                        st.error("Error: " + response.text)
                except Exception as e:
                    st.error(f"Server not reachable: {e}")

# -----------------------------
# Tab 2: Evaluate Accuracy
# -----------------------------
with tab2:
    st.subheader("Evaluate chatbot performance")
    num_samples = st.slider("Select number of samples:", min_value=5, max_value=100, value=20, step=5)

    if st.button("Run Evaluation", key="eval_button"):
        with st.spinner("Evaluating chatbot accuracy..."):
            try:
                response = requests.get(f"http://127.0.0.1:8000/evaluate?num_samples={num_samples}")
                if response.status_code == 200:
                    data = response.json()
                    avg_similarity = data["average_similarity"]
                    similarities = data["similarities"]

                    # Metrics in columns
                    col1, col2 = st.columns(2)
                    col1.metric("Average Semantic Similarity", f"{avg_similarity:.4f}")
                    col2.metric("Number of Samples", f"{data['num_samples']}")

                    # Histogram chart
                    st.markdown("### Similarity Distribution")
                    df_sim = pd.DataFrame({"Similarity": similarities})
                    fig, ax = plt.subplots(figsize=(8,4))
                    sns.histplot(df_sim["Similarity"], bins=10, kde=True, color="#00FF9F", ax=ax)
                    ax.set_facecolor("#0E1117")
                    ax.tick_params(colors="white")
                    ax.xaxis.label.set_color("white")
                    ax.yaxis.label.set_color("white")
                    st.pyplot(fig)

                    # Top 3 & Bottom 3
                    st.markdown("### Top 3 Most Similar Responses")
                    for sim in sorted(similarities, reverse=True)[:3]:
                        st.success(f"✅ Similarity: {sim:.4f}")

                    st.markdown("### Bottom 3 Least Similar Responses")
                    for sim in sorted(similarities)[:3]:
                        st.error(f"❌ Similarity: {sim:.4f}")

                    # Dark themed footer image (stable URL)
                    st.image("https://raw.githubusercontent.com/madhukeshsingh/assets/main/ai_chatbot_dark.png", caption="AI Chatbot Visualization", use_column_width=True)

                else:
                    st.error("Error: " + response.text)
            except Exception as e:
                st.error(f"Server not reachable: {e}")


st.markdown("This is an example of a well-structured 🚀 :yellow[Chatbot]")
st.markdown("---")
st.caption("Made with ❤️ by Madhukesh .")