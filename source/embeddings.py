import os

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpointEmbeddings

load_dotenv()

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")

if not HF_TOKEN:
    raise RuntimeError(
        "HF_TOKEN is missing. Add a Hugging Face access token "
        "to the service environment."
    )

# Call Hugging Face remotely instead of loading PyTorch and the model
# into the 512 MiB Render instance. Keep the same model and 384-D
# embedding space used to build the existing Pinecone index.
embeddings = HuggingFaceEndpointEmbeddings(
    model=MODEL_NAME,
    task="feature-extraction",
    huggingfacehub_api_token=HF_TOKEN,
)
