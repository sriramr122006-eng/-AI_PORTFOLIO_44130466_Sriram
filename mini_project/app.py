
import streamlit as st
import pandas as pd
import json
from groq import Groq

# =====================================================
# 1. APPLICATION CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI App Review Analyzer",
    page_icon="📱",
    layout="wide"
)

st.title("📱 AI App Review Analyzer")
st.caption("Analyze app reviews, discover bugs, and build a prioritized product backlog.")

API_KEY = st.secrets.get("GROQ_API_KEY", "")
MODEL = "openai/gpt-oss-20b"

REQUIRED_COLUMNS = [
    "review_id",
    "app_version",
    "stars",
    "review_date",
    "review_text",
    "device"
]

CATEGORIES = [
    "Bug",
    "Feature Request",
    "Praise",
    "Other"
]


# =====================================================
# 2. HELPER FUNCTIONS
# =====================================================

def extract_json(text, expected_type=dict):
    """Extract JSON from an AI response."""

    text = text.strip()

    if text.startswith("```"):
        text = text.replace("```json", "").replace("```", "").strip()

    start_char = "[" if expected_type == list else "{"
    end_char = "]" if expected_type == list else "}"

    start = text.find(start_char)
    end = text.rfind(end_char)

    if start == -1 or end == -1:
        raise ValueError("AI did not return valid JSON.")

    return json.loads(text[start:end + 1])


def classify_review(client, review):
    """Classify one review."""

    prompt = f"""
    You are an expert mobile application review analyst.

    Classify the review into exactly ONE category:
    Bug, Feature Request, Praise, or Other.

    Rules:
    - Bug: Application errors, crashes, failures, or problems.
    - Feature Request: Requests for new features or improvements.
    - Praise: Positive feedback.
    - Other: Anything that does not fit the categories.

    Return only valid JSON:
    {{
        "category": "Bug",
        "reason": "Short explanation"
    }}

    Review:
    {str(review)[:1500]}
    """

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    data = extract_json(response.choices[0].message.content)

    category = data.get("category", "Other")

    if category not in CATEGORIES:
        category = "Other"

    return {
        "category": category,
        "reason": str(data.get("reason", ""))
    }


def cluster_reviews(client, reviews):
    """Group similar reviews into backlog topics."""

    prompt = f"""
    You are a product manager analyzing mobile app feedback.

    Group reviews into meaningful bug or feature-request topics.

    IMPORTANT:
    - Similar reviews must receive the same cluster_title.
    - Different problems must receive different titles.
    - Do not combine unrelated requests.
    - Preserve every review_id exactly.
    - Do not invent review IDs.
    - Give each cluster a clear user story.

    User story format:
    As a user, I want ... so that ...

    Return ONLY a valid JSON array:

    [
        {{
            "review_id": "123",
            "cluster_title": "App crashes during login",
            "user_story": "As a user, I want stable login so that I can access my account."
        }}
    ]

    Reviews:
    {json.dumps(reviews, ensure_ascii=False)}
    """

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return extract_json(
        response.choices[0].message.content,
        expected_type=list
    )


# =====================================================
# 3. CSV UPLOAD
# =====================================================

uploaded_file = st.file_uploader(
    "Upload your app_reviews.csv file",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Upload your CSV file to begin.")
    st.stop()


# =====================================================
# 4. DATA VALIDATION
# =====================================================

try:
    df = pd.read_csv(uploaded_file)

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        st.error(f"Missing columns: {missing_columns}")
        st.stop()

    if df.empty:
        st.error("The uploaded CSV file is empty.")
        st.stop()

    if df["review_id"].isna().any():
        st.error("Some reviews have missing review IDs.")
        st.stop()

    if df["review_id"].duplicated().any():
        st.error("Duplicate review IDs found. Each review ID must be unique.")
        st.stop()

    df["stars"] = pd.to_numeric(df["stars"], errors="coerce")

    if not df["stars"].dropna().between(1, 5).all():
        st.error("Star ratings must be between 1 and 5.")
        st.stop()

    df["review_text"] = df["review_text"].fillna("").astype(str)

    if (df["review_text"].str.strip() == "").any():
        st.error("Some reviews have empty review text.")
        st.stop()

    st.success(f"Successfully loaded {len(df)} reviews!")

except Exception as e:
    st.error(f"Unable to read CSV: {e}")
    st.stop()


# =====================================================
# 5. DATASET OVERVIEW
# =====================================================

st.header("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Reviews", len(df))
col2.metric("Average Rating", f"{df['stars'].mean():.2f} / 5")
col3.metric("App Versions", df["app_version"].nunique())

with st.expander("View Uploaded Reviews"):
    st.dataframe(df, use_container_width=True)


# =====================================================
# 6. APP VERSION ANALYSIS
# =====================================================

st.header("⭐ App Version Rating Analysis")

ratings = (
    df.groupby("app_version")["stars"]
    .agg(["mean", "count"])
    .reset_index()
)

ratings.columns = [
    "App Version",
    "Average Rating",
    "Total Reviews"
]

ratings["Average Rating"] = ratings["Average Rating"].round(2)

st.dataframe(ratings, use_container_width=True)

st.bar_chart(
    ratings.set_index("App Version")["Average Rating"]
)


# =====================================================
# 7. GROQ AI CLASSIFICATION
# =====================================================

st.header("🤖 AI Review Classification")

if "classified_df" not in st.session_state:
    st.session_state.classified_df = None

if "backlog_df" not in st.session_state:
    st.session_state.backlog_df = None

if st.button("🚀 Classify Reviews with Groq AI"):

    if not API_KEY:
        st.error("Add GROQ_API_KEY to .streamlit/secrets.toml first.")
        st.stop()

    client = Groq(api_key=API_KEY)

    results = []

    progress = st.progress(0)
    status = st.empty()

    for index, row in df.reset_index(drop=True).iterrows():

        status.write(
            f"Analyzing review {index + 1} of {len(df)}"
        )

        try:
            result = classify_review(
                client,
                row["review_text"]
            )

            results.append({
                "review_id": row["review_id"],
                "category": result["category"],
                "reason": result["reason"]
            })

        except Exception as e:

            results.append({
                "review_id": row["review_id"],
                "category": "Other",
                "reason": f"AI error: {str(e)[:150]}"
            })

        progress.progress((index + 1) / len(df))

    result_df = pd.DataFrame(results)

    final_df = df.merge(
        result_df,
        on="review_id",
        how="left",
        validate="one_to_one"
    )

    st.session_state.classified_df = final_df
    st.session_state.backlog_df = None

    status.success("Classification completed!")


# =====================================================
# 8. DISPLAY CLASSIFICATION RESULTS
# =====================================================

final_df = st.session_state.classified_df

if final_df is not None:

    st.subheader("Classification Results")

    st.dataframe(
        final_df,
        use_container_width=True
    )

    st.subheader("Category Distribution")

    category_counts = (
        final_df["category"]
        .value_counts()
        .reindex(CATEGORIES, fill_value=0)
    )

    st.bar_chart(category_counts)

    st.download_button(
        "⬇️ Download Classified Reviews",
        final_df.to_csv(index=False).encode("utf-8"),
        "classified_reviews.csv",
        "text/csv"
    )


    # =================================================
    # 9. AI BACKLOG CLUSTERING
    # =================================================

    st.header("📌 AI Product Backlog")

    if st.button("Generate Product Backlog"):

        if not API_KEY:
            st.error("Groq API key is missing.")
            st.stop()

        client = Groq(api_key=API_KEY)

        relevant = final_df[
            final_df["category"].isin(
                ["Bug", "Feature Request"]
            )
        ].copy()

        if relevant.empty:
            st.info("No bugs or feature requests found.")

        else:

            review_records = relevant[
                ["review_id", "category", "review_text"]
            ].to_dict("records")

            all_clusters = []
            batch_size = 30

            progress = st.progress(0)
            status = st.empty()

            for start in range(0, len(review_records), batch_size):

                batch = review_records[
                    start:start + batch_size
                ]

                status.write(
                    f"Grouping reviews {start + 1} "
                    f"to {start + len(batch)}"
                )

                try:
                    clusters = cluster_reviews(
                        client,
                        batch
                    )

                    all_clusters.extend(clusters)

                except Exception as e:
                    st.warning(
                        f"Could not process one batch: {e}"
                    )

                progress.progress(
                    min(start + batch_size, len(review_records))
                    / len(review_records)
                )

            cluster_df = pd.DataFrame(all_clusters)

            if cluster_df.empty:
                st.warning("No valid backlog clusters were generated.")

            else:

                # Only accept known review IDs.
                cluster_df = cluster_df[
                    cluster_df["review_id"].isin(
                        relevant["review_id"]
                    )
                ]

                # Remove duplicate assignments.
                cluster_df = cluster_df.drop_duplicates(
                    subset=["review_id"],
                    keep="first"
                )

                # Merge AI cluster information with original data.
                backlog_data = relevant.merge(
                    cluster_df,
                    on="review_id",
                    how="inner",
                    validate="one_to_one"
                )

                # Calculate counts using Pandas.
                backlog = (
                    backlog_data.groupby(
                        ["cluster_title", "category"],
                        as_index=False
                    )
                    .agg(
                        request_count=(
                            "review_id",
                            "nunique"
                        ),
                        user_story=(
                            "user_story",
                            "first"
                        ),
                        review_ids=(
                            "review_id",
                            lambda x: ", ".join(map(str, x))
                        )
                    )
                )

                # Device breakdown.
                device_counts = (
                    backlog_data.groupby(
                        ["cluster_title", "device"]
                    )["review_id"]
                    .nunique()
                    .unstack(fill_value=0)
                )

                for device in ["Android", "iOS"]:

                    if device in device_counts.columns:
                        backlog[device] = (
                            backlog["cluster_title"]
                            .map(device_counts[device])
                            .fillna(0)
                            .astype(int)
                        )
                    else:
                        backlog[device] = 0

                # App version breakdown.
                version_counts = (
                    backlog_data.groupby(
                        ["cluster_title", "app_version"]
                    )["review_id"]
                    .nunique()
                    .unstack(fill_value=0)
                )

                for version in version_counts.columns:

                    backlog[str(version)] = (
                        backlog["cluster_title"]
                        .map(version_counts[version])
                        .fillna(0)
                        .astype(int)
                    )

                backlog = backlog.sort_values(
                    "request_count",
                    ascending=False
                ).reset_index(drop=True)

                st.session_state.backlog_df = backlog

                status.success("Product backlog generated!")


    # =================================================
    # 10. DISPLAY PRODUCT BACKLOG
    # =================================================

    backlog = st.session_state.backlog_df

    if backlog is not None:

        st.subheader("Prioritized Backlog")

        st.dataframe(
            backlog.drop(columns=["review_ids"]),
            use_container_width=True
        )

        st.subheader("🏆 Top 5 User Stories")

        for index, item in backlog.head(5).iterrows():

            st.markdown(
                f"**{index + 1}. {item['cluster_title']}**"
            )

            st.write(
                f"Category: {item['category']}"
            )

            st.write(
                f"Review Count: {item['request_count']}"
            )

            st.write(
                item["user_story"]
            )

            st.divider()

        st.subheader("📈 Backlog Priority Chart")

        st.bar_chart(
            backlog.set_index("cluster_title")["request_count"]
        )

        st.download_button(
            "⬇️ Download Product Backlog CSV",
            backlog.to_csv(index=False).encode("utf-8"),
            "product_backlog.csv",
            "text/csv"
        )


# =====================================================
# 11. FOOTER
# =====================================================

st.divider()

st.caption(
    "AI App Review Analyzer | Built with Streamlit, "
    "Pandas and Groq AI"
)
