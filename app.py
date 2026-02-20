import os
import streamlit as st
from dotenv import load_dotenv

# 1. LOAD ENV VARIABLES FIRST! (This catches the Telemetry opt-out immediately)
load_dotenv()

# 2. Now it is safe to import CrewAI and PyPDF2
from PyPDF2 import PdfReader
from crew import AntiPlagiarismCrew


def extract_text_from_pdf(pdf_file):
    """Helper function to read PDF and extract text."""
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        # Extract text from each page and append
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text


def run():
    # 1. Dashboard Configuration
    st.set_page_config(page_title="Agentic Anti-Plagiarism", page_icon="🕵️‍♂️", layout="wide")
    st.title("🕵️‍♂️ Multi-Agent Anti-Plagiarism System")
    st.write("Detect, rewrite, and translate content autonomously using CrewAI & Groq.")

    # 2. Sidebar for Configuration Variables
    with st.sidebar:
        st.header("⚙️ Configuration")
        target_language = st.selectbox("Target Language",
                                       ["German", "English", "French", "Spanish", "Hindi", "Marathi"])
        target_tone = st.selectbox("Target Tone", ["Academic", "Conversational", "Professional", "Casual"])

    # 3. Main Content Input Area
    st.subheader("1. Input your content")
    input_method = st.radio("Choose input method:", ["Paste Text", "Upload PDF"])

    raw_text = ""

    if input_method == "Paste Text":
        raw_text = st.text_area("Paste your text here:", height=200)
    else:
        uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])
        if uploaded_file is not None:
            # Call our helper function to read the uploaded file
            raw_text = extract_text_from_pdf(uploaded_file)
            st.success("PDF processed successfully! Preview below:")
            st.text_area("Extracted Text Preview", raw_text, height=150, disabled=True)

    # 4. Execution Button & Output Processing
    if st.button("🚀 Run Anti-Plagiarism Crew"):
        if not raw_text.strip():
            st.error("Please provide some text or upload a valid PDF first.")
        else:
            # Streamlit spinner provides UI feedback while the LLM runs
            with st.spinner("The Crew is working... Detective, Wordsmith, and Judge are on the case!"):

                # Map our Streamlit UI variables to the YAML placeholders
                inputs = {
                    'raw_text': raw_text,
                    'target_language': target_language,
                    'target_tone': target_tone
                }

                try:
                    # Execute the crew
                    result = AntiPlagiarismCrew().crew().kickoff(inputs=inputs)

                    # --- STRUCTURED DASHBOARD OUTPUT ---
                    st.success("✅ Analysis and Rewriting Complete!")

                    # 1. The Final Polished Text (from the Judge)
                    st.subheader("📝 Final Output")
                    final_text = result.raw
                    st.info(final_text)

                    # Download Button for the final text
                    st.download_button(
                        label="📥 Download Final Text",
                        data=final_text,
                        file_name="plagiarism_free_output.txt",
                        mime="text/plain"
                    )

                    # 2. Expandable Detective Report
                    with st.expander("🕵️‍♂️ View Detective's Plagiarism Report"):
                        st.markdown(result.tasks_output[0].raw)

                    # 3. Expandable Token Usage Stats
                    with st.expander("📊 Execution Metrics (Token Usage)"):
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Total Tokens", result.token_usage.total_tokens)
                        col2.metric("Prompt Tokens", result.token_usage.prompt_tokens)
                        col3.metric("Completion Tokens", result.token_usage.completion_tokens)

                except Exception as e:
                    st.error(f"An error occurred during execution: {e}")


if __name__ == "__main__":
    run()

