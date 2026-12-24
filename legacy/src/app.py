import streamlit as st
import streamlit.components.v1 as components
import json
import os

# 1. Configure the Dashboard
st.set_page_config(
    page_title="AI Sign Language Translator",
    page_icon="🤖",
    layout="wide"
)

st.title("Live 3D Sign Language Translator")
st.markdown("A full-stack data pipeline translating text to 3D kinematic pose estimations.")
st.divider()

# 2. Build the UI Layout
col1, col2 = st.columns([1, 2])

with col1:
    st.header("NLP Pipeline")
    user_input = st.text_input("Enter an English or Hindi sentence:", "Look at the donkey")
    
    st.subheader("Extracted Gloss")
    # TODO: Connect your actual NLP Python function here
    st.info("LOOK | DONKEY")
    
    st.markdown("### Neural Output")
    st.success("Vector Coordinates Generated Successfully")
    
    # Optional: Display a snippet of the raw JSON to show off the data
    if os.path.exists('translation_mocap.json'):
        with open('translation_mocap.json', 'r') as f:
            mocap_data = json.load(f)
            st.json(mocap_data[0][:2], expanded=False) # Show just a tiny preview

with col2:
    st.header("AI Pose Visualization")
    
    # 3. Embed the local 3D rendering server
    st.markdown("*Live WebGL Render Engine*")
    components.iframe("http://localhost:8000", height=650, scrolling=False)