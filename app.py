import os
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Research Paper Copilot", layout="wide")
st.title("Research Paper Copilot")

with st.sidebar:
    st.subheader("API Status")
    try:
        health_resp = requests.get(f"{API_BASE_URL}/health", timeout=5)
        health_resp.raise_for_status()
        st.success(f"Connected ({API_BASE_URL})")
        api_online = True
    except Exception as exc:
        st.error(f"API offline: {exc}")
        api_online = False

    st.divider()
    st.subheader("Upload Folder of PDFs")
    uploaded_pdfs = st.file_uploader(
        "Choose a folder",
        type=["pdf"],
        accept_multiple_files="directory",
        key="pdf_dir_uploader",
    )
    reindex = st.checkbox("Force reindex (--reindex)", value=False)

    if st.button("Upload & Ingest Folder", disabled=not api_online, use_container_width=True):
        if not uploaded_pdfs:
            st.warning("Pick a folder containing PDFs first.")
        else:
            multipart_files = [
                (
                    "files",
                    (
                        os.path.basename(f.name),
                        f.getvalue(),
                        "application/pdf",
                    ),
                )
                for f in uploaded_pdfs
                if f.name.lower().endswith(".pdf")
            ]
            try:
                with st.spinner(f"Uploading {len(multipart_files)} PDF(s) and indexing..."):
                    resp = requests.post(
                        f"{API_BASE_URL}/upload",
                        files=multipart_files,
                        params={"reindex": str(reindex).lower()},
                        timeout=300,
                    )
                    resp.raise_for_status()
                    st.json(resp.json())
            except Exception as exc:
                st.error(f"Upload failed: {exc}")

    st.divider()
    st.subheader("Retrieval Settings")
    top_k = st.slider("top_k", min_value=1, max_value=10, value=3)
    model = st.text_input("Ollama model", value="llama3.2")
    source_filter = st.text_input("Source filter (optional)", value="")

query = st.text_area("Ask a question across your ingested PDFs", height=100)

if st.button("Ask", type="primary", disabled=not api_online):
    if not query.strip():
        st.warning("Enter a question first.")
    else:
        payload = {
            "query": query.strip(),
            "top_k": top_k,
            "model": model.strip() or "llama3.2",
            "source_filter": source_filter.strip() or None,
        }
        try:
            with st.spinner("Retrieving and generating grounded answer..."):
                resp = requests.post(f"{API_BASE_URL}/ask", json=payload, timeout=180)
                resp.raise_for_status()
                data = resp.json()

            st.subheader("Answer")
            st.write(data.get("answer", ""))

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Verified citations**")
                citations = data.get("citations", [])
                st.write(citations if citations else "None")
            with col2:
                st.markdown("**Unverified citations**")
                unverified = data.get("unverified_citations", [])
                st.write(unverified if unverified else "None")

            sources = data.get("sources", [])
            if sources:
                st.subheader("Retrieved sources")
                st.dataframe(sources, use_container_width=True)
        except Exception as exc:
            st.error(f"Request failed: {exc}")