import os
import json
import requests
from datetime import datetime
from dotenv import load_dotenv

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import (
    UnstructuredPDFLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredMarkdownLoader
)

load_dotenv()

GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = "gemini-2.0-flash"


def get_feature_metadata(feature_name):
    dummy_metadata = {
        "node_cpu_seconds_total": {
            "description": "Total time the CPU spent in different modes",
            "component": "Node",
            "unit": "seconds",
            "normal_range": "8000-10000"
        },
        "ran_dl_throughput": {
            "description": "Downlink throughput at RAN interface",
            "component": "gNB",
            "unit": "Mbps",
            "normal_range": "20-50"
        }
    }
    return dummy_metadata.get(feature_name, {})


def index_documents():
    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    persist_dir = "./chroma_rag_index"
    loaders = []

    for filename in os.listdir("./docs"):
        path = os.path.join("./docs", filename)
        if filename.endswith(".pdf"):
            loaders.append(UnstructuredPDFLoader(path))
        elif filename.endswith(".docx"):
            loaders.append(UnstructuredWordDocumentLoader(path))
        elif filename.endswith(".md"):
            loaders.append(UnstructuredMarkdownLoader(path))
        elif filename.endswith(".json") and "grafana" in filename:
            with open(path, 'r') as f:
                json_data = json.load(f)
                content = json.dumps(json_data, indent=2)
                temp_path = f"./docs/{filename}.txt"
                with open(temp_path, "w") as tf:
                    tf.write(content)
                loaders.append(UnstructuredMarkdownLoader(temp_path))

    all_docs = []
    for loader in loaders:
        try:
            docs = loader.load()
            all_docs.extend(docs)
        except Exception as e:
            print(f"Error loading: {loader} => {e}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)
    docs = splitter.split_documents(all_docs)
    vectordb = Chroma.from_documents(documents=docs, embedding=embedding, persist_directory=persist_dir)
    print(f"Indexed {len(docs)} chunks from documents into ChromaDB.")


def load_latest_rca_json():
    rca_dir = "RCA_inferences"
    rca_files = [f for f in os.listdir(rca_dir) if f.endswith("_RCA.json")]
    if not rca_files:
        raise FileNotFoundError("No _RCA.json file found in RCA_inferences directory.")
    latest_file = max(rca_files, key=lambda f: os.path.getctime(os.path.join(rca_dir, f)))
    print(f"Using RCA file: {latest_file}")
    with open(os.path.join(rca_dir, latest_file), "r") as f:
        return json.load(f), latest_file


def query_gemini(prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}
    payload = {
        "contents": [
            {
                "parts": [{"text": prompt}]
            }
        ]
    }

    response = requests.post(url, headers=headers, json=payload)
    if response.status_code == 200:
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]
    else:
        return f"[ERROR] Gemini API {response.status_code}: {response.text}"


def run_pipeline_from_rca_file():
    rca_data, filename = load_latest_rca_json()

    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory="./chroma_rag_index", embedding_function=embedding)
    retriever = vectordb.as_retriever(search_type="mmr", k=3)

    # Build unified prompt
    prompt_lines = [
        f"You are an expert RCA assistant. The RCA system has flagged the following features as root causes.",
        f"File: {filename}\n"
    ]

    for method, result in rca_data.items():
        prompt_lines.append(f"Method: {method}")
        root_cause_features = result if isinstance(result, list) else result.get("root_causes", [])
        if not isinstance(root_cause_features, list):
            continue

        for feature in root_cause_features:
            meta = get_feature_metadata(feature)
            docs = retriever.get_relevant_documents(feature)
            context = "\n".join([doc.page_content for doc in docs])
            prompt_lines.extend([
                f"\nFeature: {feature}",
                f"- Component: {meta.get('component', 'Unknown')}",
                f"- Description: {meta.get('description', 'N/A')}",
                f"- Unit: {meta.get('unit', 'N/A')}",
                f"- Normal Range: {meta.get('normal_range', 'N/A')}",
                f"- Context:\n{context}"
            ])

    prompt_lines.append("\nFor each feature above, explain:")
    prompt_lines.append("1. What the metric means")
    prompt_lines.append("2. Why an anomaly is problematic")
    prompt_lines.append("3. How it affects the system")
    prompt_lines.append("4. Suggested mitigation strategies")

    full_prompt = "\n".join(prompt_lines)
    explanation = query_gemini(full_prompt)


    html_lines = [
        "<!DOCTYPE html>",
        "<html lang='en'>",
        "<head>",
        "<meta charset='UTF-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1.0'>",
        "<title>RCA Explainability Report</title>",
        "<script src='https://cdn.jsdelivr.net/npm/marked/marked.min.js'></script>",
        "<style>",
        "body { font-family: 'Segoe UI', sans-serif; margin: 0; padding: 2rem; background-color: #f4f4f9; color: #333; transition: background 0.3s ease; }",
        "h1, h3 { color: #2c3e50; }",
        ".container { max-width: 960px; margin: auto; }",
        ".toggle { position: fixed; top: 1rem; right: 1rem; background: #3498db; color: white; border: none; padding: 0.5rem 1rem; border-radius: 4px; cursor: pointer; }",
        "@media (max-width: 600px) { body { padding: 1rem; } }",
        "body.dark-mode { background-color: #1e1e1e; color: #e0e0e0; }",
        "body.dark-mode #markdown-content { background-color: #2c2c2c; color: #e0e0e0; }",
        "#markdown-content { padding: 1rem; background: #f0f0f0; border-left: 4px solid #3498db; white-space: pre-wrap; }",
        "</style>",
        "</head>",
        "<body>",
        # "<button class='toggle' onclick='toggleDarkMode()'>🌙 Toggle Theme</button>",
        "<div class='container'>",
        f"<h1>RCA Explainability Report</h1>",
        f"<h3>Generated using: <code>{GEMINI_MODEL}</code></h3>",
        f"<h4>Source File: {filename}</h4>",
        "<div id='markdown-content'></div>",
        "<script type='text/markdown' id='md-source'>",
        explanation,
        "</script>",
        "<script>",
        "const rawMarkdown = document.getElementById('md-source').textContent;",
        "document.getElementById('markdown-content').innerHTML = marked.parse(rawMarkdown);",
        "function toggleDarkMode() {",
        "  document.body.classList.toggle('dark-mode');",
        "}",
        "</script>",
        "</div>",
        "</body>",
        "</html>"
    ]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_filename = f"rca_explanation_report_{timestamp}.html"
    with open(report_filename, "w") as f:
        f.write("\n".join(html_lines))

    print(f"\n✅ HTML report saved to: {report_filename}")



if __name__ == "__main__":
    index_documents()
    run_pipeline_from_rca_file()