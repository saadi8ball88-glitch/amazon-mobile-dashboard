import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

st.set_page_config(
    page_title="Amazon Mobile App Reviews Dashboard",
    layout="wide"
)

st.title("📱 Amazon Mobile App Reviews Dashboard")

# ==========================
# Sidebar Filters
# ==========================

st.sidebar.title("Filters")

selected_sentiment = st.sidebar.selectbox(
    "Select Sentiment",
    ["All", "Positive", "Negative", "Neutral"]
)

# ==========================
# Load Dataset
# ==========================

@st.cache_data
def load_data():
    df = pd.read_csv(
        "amazon_reviews_us_Mobile_Apps_v1_00.tsv",
        sep="\t",
        nrows=50000
    )
    return df

df = load_data()

# ==========================
# Cleaning
# ==========================

df = df.dropna(subset=["review_body"])

df["review_date"] = pd.to_datetime(df["review_date"])

# ==========================
# Sentiment Function
# ==========================

def get_sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"

df["Sentiment"] = df["star_rating"].apply(get_sentiment)

# Apply Filter

if selected_sentiment != "All":
    df = df[df["Sentiment"] == selected_sentiment]

# ==========================
# Tabs
# ==========================

tab1, tab2, tab3 = st.tabs([
    "📊 Overview",
    "📝 Text Analytics",
    "🌐 Network Analysis"
])
with tab1:

    st.header("📊 Dashboard Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Reviews", len(df))
    col2.metric("Total Customers", df["customer_id"].nunique())
    col3.metric("Total Products", df["product_id"].nunique())
    col4.metric("Average Rating", round(df["star_rating"].mean(), 2))

    # ==========================
    # Sentiment Distribution
    # ==========================

    st.header("😊 Sentiment Distribution")

    fig1, ax1 = plt.subplots(figsize=(8,5))

    df["Sentiment"].value_counts().plot(
        kind="bar",
        ax=ax1
    )

    st.pyplot(fig1)

    # ==========================
    # Reviews Over Time
    # ==========================

    st.header("📈 Reviews Over Time")

    reviews_over_time = (
        df.groupby("review_date")
        .size()
        .reset_index(name="reviews")
    )

    fig2, ax2 = plt.subplots(figsize=(10,5))

    ax2.plot(
        reviews_over_time["review_date"],
        reviews_over_time["reviews"]
    )

    st.pyplot(fig2)

    # ==========================
    # Top Apps
    # ==========================

    st.header("🏆 Top 10 Most Reviewed Apps")

    top_products = (
        df["product_title"]
        .value_counts()
        .head(10)
    )

    fig3, ax3 = plt.subplots(figsize=(10,6))

    top_products.plot(
        kind="barh",
        ax=ax3
    )

    st.pyplot(fig3)

    # ==========================
    # Dataset Preview
    # ==========================

    st.header("📋 Dataset Preview")

    st.dataframe(df.head(20))
# =====================================================
# TEXT ANALYTICS TAB
# =====================================================

with tab2:

    st.header("☁️ Word Cloud")

    text = " ".join(df["review_body"].astype(str))

    wordcloud = WordCloud(
        width=1200,
        height=600,
        background_color="white"
    ).generate(text)

    fig4, ax4 = plt.subplots(figsize=(12,6))

    ax4.imshow(wordcloud, interpolation="bilinear")
    ax4.axis("off")

    st.pyplot(fig4)

    # ==========================
    # Topic Modeling
    # ==========================

    st.header("📌 Topic Modeling Results")

    st.subheader("Topic 1")
    st.write("game fun play love like games good really playing great")

    st.subheader("Topic 2")
    st.write("great love app easy fun use ok works old relaxing")

    st.subheader("Topic 3")
    st.write("br 34 app like amp just awesome make free nice")

    st.subheader("Topic 4")
    st.write("app good kindle work update amazon does just use doesn")

    st.subheader("Topic 5")
    st.write("time like don app game really best way enjoy just")

# =====================================================
# NETWORK ANALYSIS TAB
# =====================================================

with tab3:

    st.header("🌐 Network Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Nodes", 6593)

    with col2:
        st.metric("Total Edges", 5000)

    st.subheader("Top Influential Nodes (Degree Centrality)")

    network_df = pd.DataFrame({
        "Node": [
            "B01248YO8E",
            "B00N28818A",
            "B004GJDQT8",
            "B0119R2DB6",
            "51487923"
        ],
        "Centrality": [
            0.0206,
            0.0116,
            0.0087,
            0.0081,
            0.0074
        ]
    })

    st.dataframe(network_df)




    