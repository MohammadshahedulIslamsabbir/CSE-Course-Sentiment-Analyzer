
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

nltk.download("vader_lexicon", quiet=True)

st.set_page_config(
    page_title="CSE Course Sentiment Analyzer",
    layout="wide"
)

sia = SentimentIntensityAnalyzer()

file_path = "F:/python project/output/sentiment_analyzed_course_reviews.csv"
df = pd.read_csv(file_path)

if "page" not in st.session_state:
    st.session_state.page = "Live Sentiment Analyzer"

st.title("CSE Course Sentiment Analyzer")
st.caption("Student Review Analysis and Course Satisfaction Dashboard")

st.divider()

pages = [
    ("Live Sentiment Analyzer", ":material/psychology:"),
    ("Dashboard Overview", ":material/dashboard:"),
    ("Sentiment Visualization", ":material/monitoring:"),
    ("Course-wise Sentiment Analysis", ":material/menu_book:"),
    ("Historical Review Explorer", ":material/manage_search:")
]

nav_columns = st.columns(5)

for i, (page, icon) in enumerate(pages):
    with nav_columns[i]:
        if st.button(
            page,
            icon=icon,
            key=f"nav_{i}",
            type="primary" if st.session_state.page == page else "secondary",
            use_container_width=True
        ):
            st.session_state.page = page
            st.rerun()

st.divider()

sentiment_counts = df["sentiment"].value_counts()

total_reviews = len(df)
positive_reviews = sentiment_counts.get("Positive", 0)
negative_reviews = sentiment_counts.get("Negative", 0)
neutral_reviews = sentiment_counts.get("Neutral", 0)

if st.session_state.page == "Live Sentiment Analyzer":

    st.header("Live Sentiment Analyzer")
    st.write("Write your course review and analyze its sentiment.")

    with st.form("review_form"):
        user_review = st.text_area(
            "Write your course review:",
            placeholder="Example: This course is amazing! The teacher explains everything clearly.",
            height=150
        )

        analyze_button = st.form_submit_button(
            "Analyze Review",
            use_container_width=True
        )

    if analyze_button:

        if user_review.strip():

            scores = sia.polarity_scores(user_review)
            compound = scores["compound"]

            if compound >= 0.05:
                sentiment = "Positive"
                emoji = "😊"
                st.success("😊 Positive Sentiment")

            elif compound <= -0.05:
                sentiment = "Negative"
                emoji = "😞"
                st.error("😞 Negative Sentiment")

            else:
                sentiment = "Neutral"
                emoji = "😐"
                st.info("😐 Neutral Sentiment")

            st.subheader("Analysis Result")

            col1, col2 = st.columns(2)

            col1.metric("Sentiment", f"{emoji} {sentiment}")
            col2.metric("Compound Score", round(compound, 4))

            st.subheader("Sentiment Score Visualization")

            col1, col2, col3 = st.columns(3)

            col1.metric("Positive", f"{scores['pos'] * 100:.1f}%")
            col2.metric("Negative", f"{scores['neg'] * 100:.1f}%")
            col3.metric("Neutral", f"{scores['neu'] * 100:.1f}%")

            st.write("Positive Score")
            st.progress(scores["pos"])

            st.write("Negative Score")
            st.progress(scores["neg"])

            st.write("Neutral Score")
            st.progress(scores["neu"])

        else:
            st.warning("Please write a review before analyzing.")

elif st.session_state.page == "Dashboard Overview":

    st.header("Dashboard Overview")
    st.write("Overall statistics of student course reviews.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Reviews", total_reviews)
    col2.metric("Positive", positive_reviews)
    col3.metric("Negative", negative_reviews)
    col4.metric("Neutral", neutral_reviews)

    st.divider()

    st.subheader("Overall Sentiment Summary")

    summary = pd.DataFrame({
        "Sentiment": ["Positive", "Negative", "Neutral"],
        "Reviews": [
            positive_reviews,
            negative_reviews,
            neutral_reviews
        ]
    })

    st.bar_chart(
        summary.set_index("Sentiment"),
        y="Reviews"
    )

    st.subheader("Sentiment Percentages")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Positive Rate",
        f"{positive_reviews / total_reviews * 100:.1f}%" if total_reviews else "0%"
    )

    col2.metric(
        "Negative Rate",
        f"{negative_reviews / total_reviews * 100:.1f}%" if total_reviews else "0%"
    )

    col3.metric(
        "Neutral Rate",
        f"{neutral_reviews / total_reviews * 100:.1f}%" if total_reviews else "0%"
    )

elif st.session_state.page == "Sentiment Visualization":

    st.header("Sentiment Visualization")
    st.write("Explore the distribution of student opinions.")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Sentiment Distribution")

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.pie(
            sentiment_counts.reindex(
                ["Positive", "Negative", "Neutral"],
                fill_value=0
            ),
            labels=["Positive", "Negative", "Neutral"],
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title("Overall Sentiment Distribution")

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        st.subheader("Sentiment Count")

        chart_data = sentiment_counts.reindex(
            ["Positive", "Negative", "Neutral"],
            fill_value=0
        )

        st.bar_chart(chart_data)

    st.divider()

    st.subheader("Sentiment Statistics")

    st.dataframe(
        pd.DataFrame({
            "Sentiment": ["Positive", "Negative", "Neutral"],
            "Total Reviews": [
                positive_reviews,
                negative_reviews,
                neutral_reviews
            ]
        }),
        use_container_width=True,
        hide_index=True
    )

elif st.session_state.page == "Course-wise Sentiment Analysis":

    st.header("Course-wise Sentiment Analysis")
    st.write("Compare student opinions across different courses.")

    course_sentiment = pd.crosstab(
        df["course"],
        df["sentiment"]
    )

    st.subheader("Course-wise Sentiment Comparison")

    st.bar_chart(course_sentiment)

    st.divider()

    st.subheader("Course-wise Review Statistics")

    st.dataframe(
        course_sentiment,
        use_container_width=True
    )

    st.subheader("Select a Course")

    selected_course = st.selectbox(
        "Choose a course:",
        sorted(df["course"].dropna().unique())
    )

    course_data = df[df["course"] == selected_course]

    course_counts = course_data["sentiment"].value_counts()

    col1, col2, col3 = st.columns(3)

    col1.metric("Positive", course_counts.get("Positive", 0))
    col2.metric("Negative", course_counts.get("Negative", 0))
    col3.metric("Neutral", course_counts.get("Neutral", 0))

elif st.session_state.page == "Historical Review Explorer":

    st.header("Historical Review Explorer")
    st.write("Search and filter your existing student review dataset.")

    course_options = ["All Courses"] + sorted(
        df["course"].dropna().unique().tolist()
    )

    sentiment_options = [
        "All Sentiments",
        "Positive",
        "Negative",
        "Neutral"
    ]

    col1, col2 = st.columns(2)

    with col1:
        selected_course = st.selectbox(
            "Filter by Course",
            course_options
        )

    with col2:
        selected_sentiment = st.selectbox(
            "Filter by Sentiment",
            sentiment_options
        )

    search_text = st.text_input(
        "Search Reviews",
        placeholder="Enter a keyword..."
    )

    filtered_df = df.copy()

    if selected_course != "All Courses":
        filtered_df = filtered_df[
            filtered_df["course"] == selected_course
        ]

    if selected_sentiment != "All Sentiments":
        filtered_df = filtered_df[
            filtered_df["sentiment"] == selected_sentiment
        ]

    if search_text.strip():
        filtered_df = filtered_df[
            filtered_df["reviews"].str.contains(
                search_text,
                case=False,
                na=False
            )
        ]

    st.metric("Matching Reviews", len(filtered_df))

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

st.divider()

st.caption(
    "CSE Course Sentiment Analyzer | Powered by Python, NLTK VADER and Streamlit"
)
