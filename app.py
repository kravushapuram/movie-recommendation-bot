import streamlit as st
from openai import OpenAI
from src.recommender import MovieRecommender
from config import OPENAI_API_TOKEN
import pandas as pd

# --------------------------
# LLM Setup (OpenAI)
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
# UI Setup
# --------------------------

st.set_page_config(
    page_title="🎬 AI Movie Recommender",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🎬 AI Movie Recommender with RAG")

st.markdown("""
This application uses:
- **Retrieval**: Pinecone vector database with OpenAI embeddings
- **Augmentation**: Hybrid search (semantic + BM25 keyword matching) + ensemble scoring  
- **Generation**: GPT-4o-mini for personalized explanations
""")

# --------------------------
# Sidebar - User & Preferences
# --------------------------

with st.sidebar:
    st.header("⚙️ Settings")
    
    user_id = st.text_input(
        "User ID (for personalization)",
        value="default",
        help="Track your preferences across sessions"
    )
    
    top_k = st.slider(
        "Number of recommendations",
        min_value=5,
        max_value=20,
        value=10
    )
    
# --------------------------
# Main Content - Search & Recommend
# --------------------------

col1, col2 = st.columns([3, 1])

with col1:
    user_input = st.text_input(
        "Enter a movie you like:",
        placeholder="e.g., Inception, The Matrix..."
    )

with col2:
    search_button = st.button("🔍 Recommend", use_container_width=True)

if search_button and user_input:
    with st.spinner("Searching similar movies..."):
        results = recommender.get_recommendations(user_input, top_k=top_k, user_id=user_id)
    
    if len(results) > 0:
        # ----- AI Explanation -----
        st.subheader("✨ AI Explanation")
        
        movies_text = "\n".join(
            [f"{idx+1}. {row['title']} ({row['year']}) - Rating: {row['vote_average']}/10 - Genres: {row['genres']}"
             for idx, (_, row) in enumerate(results.iterrows())]
        )

        prompt = f"""
        A user liked the movie: "{user_input}"

        Here are recommended movies:
        {movies_text}

        Write a friendly and engaging explanation
        describing why each of these movies are great recommendations.
        """

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )

        st.write(response.choices[0].message.content)
        
        # ----- Results Table -----
        st.subheader("📊 Top Recommendations")
        
        # Format results for display
        display_results = results.copy()
        display_results["Ensemble Score"] = display_results["ensemble_score"].round(4)
        display_results = display_results[["title", "year", "genres", "vote_average", "Ensemble Score"]]
        display_results.columns = ["Title", "Year", "Genres", "Rating", "Score"]
        display_results = display_results.reset_index(drop=True)
        display_results.index = display_results.index + 1
        
        st.dataframe(
            display_results,
            use_container_width=True,
            height=400
        )
        
        st.success(f"✅ Found {len(results)} recommendations in Pinecone vector database!")
    else:
        st.error(f"❌ No recommendations found for '{user_input}'")

# --------------------------
# Footer
# --------------------------

st.divider()
st.caption("🚀 Movie Recommendation RAG System | Using OpenAI Embeddings + Pinecone + Hybrid Search")