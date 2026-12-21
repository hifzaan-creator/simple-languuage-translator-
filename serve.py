import os
import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def get_groq_api_key() -> str:
    """Resolve GROQ_API_KEY from environment variables or Streamlit secrets."""
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        return api_key
    try:
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        return ""


st.set_page_config(page_title="LCEL Translator", page_icon="🌐")
st.title("🌐 LCEL Translator")
st.caption("Powered by LangChain (LCEL) and Groq")

groq_api_key = get_groq_api_key()
if not groq_api_key:
    with st.sidebar:
        st.header("Configuration")
        groq_api_key = st.text_input(
            "Groq API Key",
            type="password",
            help="Set GROQ_API_KEY in .env or Streamlit Secrets, or enter it here.",
        )

language = st.text_input(
    "Target Language",
    value="French",
    placeholder="e.g., French, Spanish, German, Japanese",
)
text = st.text_area(
    "Text to Translate",
    placeholder="Enter the text you want to translate...",
    height=150,
)

if st.button("Translate", type="primary"):
    if not groq_api_key:
        st.error("Please provide a Groq API key in the sidebar or Streamlit secrets.")
    elif not language.strip():
        st.warning("Please enter a target language.")
    elif not text.strip():
        st.warning("Please enter some text to translate.")
    else:
        model = ChatGroq(
            model="qwen/qwen3.8-27b",
            groq_api_key=groq_api_key,
            temperature=0,
            max_tokens=300,
        )
        prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", "Translate the following into {language}:"),
                ("user", "{text}"),
            ]
        )
        parser = StrOutputParser()
        chain = prompt_template | model | parser

        with st.spinner("Translating..."):
            try:
                result = chain.invoke({"language": language.strip(), "text": text})
                st.subheader("Translation")
                st.write(result)
            except Exception as exc:
                st.error(f"Translation failed: {exc}")
