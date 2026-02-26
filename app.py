import streamlit as st
from openai import OpenAI
from src.recommender import MovieRecommender
from config import OPENAI_API_TOKEN

# --------------------------
# LLM Setup (Local OpenAI)
# --------------------------

client = OpenAI(api_key=OPENAI_API_TOKEN)

# --------------------------
# Load Recommender
# --------------------------

@st.cache_resource
def load_recommender():
    return MovieRecommender()

recommender = load_recommender()

# --------------------------
# UI
# --------------------------

st.title("🎬 AI Movie Recommender")

user_input = st.text_input("Enter a movie you like:")

if st.button("Recommend") and user_input:

    results = recommender.get_recommendations(user_input)

    movies_text = "\n".join(
        [f"{row.title} ({row.year}) - Rating {row.vote_average}"
         for _, row in results.iterrows()]
    )

    prompt = f"""
    A user liked the movie: "{user_input}"

    Here are recommended movies:
    {movies_text}

    Write a friendly and engaging explanation
    describing why these movies are great recommendations.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )

    st.subheader("✨ AI Explanation")
    st.write(response.choices[0].message.content)

    st.subheader("📊 Raw Data")
    st.dataframe(results)