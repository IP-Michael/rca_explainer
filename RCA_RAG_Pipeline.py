from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.llms import Ollama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import (
    UnstructuredPDFLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredMarkdownLoader
)

import os
import json
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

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

def build_rag_chain(llm_choice="ollama"):
    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory="./chroma_rag_index", embedding_function=embedding)
    retriever = vectordb.as_retriever(search_type="mmr", k=3)

    if llm_choice == "gemini":
        llm = ChatGoogleGenerativeAI(
            model="gemini-pro",
            temperature=0.3,
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )
    elif llm_choice == "ollama":
        llm = Ollama(model="llama3", temperature=0.3)
    else:
        raise ValueError("Unsupported LLM selected")

    return RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

def load_latest_rca_json():
    rca_dir = "RCA_inferences"
    rca_files = [f for f in os.listdir(rca_dir) if f.endswith("_RCA.json")]
    if not rca_files:
        raise FileNotFoundError("No _RCA.json file found in RCA_inferences directory.")
    latest_file = max(rca_files, key=lambda f: os.path.getctime(os.path.join(rca_dir, f)))
    print(f"Using RCA file: {latest_file}")
    with open(os.path.join(rca_dir, latest_file), "r") as f:
        return json.load(f)

def run_pipeline_from_rca_file(llm_choice="ollama"):
    rca_data = load_latest_rca_json()
    chain = build_rag_chain(llm_choice=llm_choice)

    html_lines = ["<html><head><title>RCA Explainability Report</title></head><body>",
                  f"<h1>Explainability Report - LLM: {llm_choice.upper()}</h1>"]

    for method, result in rca_data.items():
        html_lines.append(f"<h2>Method: {method}</h2>")

        root_cause_features = result if isinstance(result, list) else result.get("root_causes", [])
        if not isinstance(root_cause_features, list):
            html_lines.append(f"<p>Invalid format for method {method}</p>")
            continue

        for feature in root_cause_features:
            meta = get_feature_metadata(feature)
            if not meta:
                html_lines.append(f"<p>No metadata for {feature}, skipped.</p>")
                continue

            query = f"""
            Feature: {feature}
            Component: {meta.get("component", "Unknown")}
            Description: {meta.get("description", "N/A")}
            Unit: {meta.get("unit", "N/A")}
            Expected Range: {meta.get("normal_range", "N/A")}

            Explain what this metric means, why an anomaly in this metric is problematic,
            how it affects the system, and suggest mitigation strategies.
            """

            explanation = chain.invoke({"query": query})
            html_lines.append(f"<h3>Feature: {feature}</h3>")
            html_lines.append(f"<pre>{explanation}</pre>")

    html_lines.append("</body></html>")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_filename = f"rca_explanation_report_{timestamp}.html"
    with open(report_filename, "w") as f:
        f.write("\n".join(html_lines))

    print(f"\n✅ HTML report saved to: {report_filename}")

if __name__ == "__main__":
    index_documents()
    run_pipeline_from_rca_file(llm_choice="gemini")