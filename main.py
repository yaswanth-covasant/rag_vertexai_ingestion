import os
import json
import uuid


# from dotenv import load_dotenv

# Google Cloud libraries
from google.cloud import aiplatform
from vertexai.language_models import  TextEmbeddingModel  

# LangChain and GCS libraries
from langchain_google_community import GCSDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import gcsfs

# --- MODIFICATION: Load environment variables from the .env file ---
# This line must be at the top, right after imports.
# load_dotenv()
credentials_path = "C:/Users/Yaswanth/rag_vertexai/service_account.json"
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_path



# --- Project and Location ---
PROJECT_ID = "rag-vertexai-471204"
REGION = "us-east1"

# --- Source Document ---
GCS_SOURCE_URI = "gs://rag_vertexai/karnataka_seva_sindhu_schemes.txt"

# --- Destination Index ---
INDEX_RESOURCE_NAME = "projects/112076060510/locations/us-central1/indexes/9143065906585272320"

# --- Processing Parameters ---
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200

# --- Temporary Storage on GCS ---
BUCKET_NAME = "rag_vertexai"
TEMP_GCS_FOLDER = f"gs://{BUCKET_NAME}/temp-embeddings"




def load_and_chunk_documents(gcs_uri, chunk_size, chunk_overlap):
    """
    Loads documents from a GCS path and splits them into chunks.
    Relies on the GOOGLE_APPLICATION_CREDENTIALS environment variable loaded by dotenv.
    """
    print(f"--- Step 1: Loading and Chunking documents from {gcs_uri} ---")
    
    loader = GCSDirectoryLoader(
        project_name=PROJECT_ID,
        bucket=gcs_uri.split("/")[2],
        prefix="/".join(gcs_uri.split("/")[3:])
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s).")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunked_docs = text_splitter.split_documents(documents)
    print(f"Successfully created {len(chunked_docs)} chunks.")
    return chunked_docs

def generate_embeddings(documents):
    """
    Takes text chunks and generates vector embeddings using a Vertex AI model.
    """
    print(f"\n--- Step 2: Generating Embeddings ---")
    model = TextEmbeddingModel.from_pretrained("text-embedding-004")
    texts_to_embed = [doc.page_content for doc in documents]
    
    print(f"Sending {len(texts_to_embed)} chunks to the embedding model...")
    BATCH_SIZE = 250
    all_embeddings = []
    
    
    for i in range(0, len(texts_to_embed), BATCH_SIZE):
        batch = texts_to_embed[i : i + BATCH_SIZE]
        
        embeddings = model.get_embeddings(batch)
        print(embeddings)
        all_embeddings.extend([e.values for e in embeddings])
        print(all_embeddings)
        print(f"  Processed batch {i // BATCH_SIZE + 1}...")
        
    print(f"Successfully generated {len(all_embeddings)} embeddings.")
    return all_embeddings

def upsert_to_vector_search(embeddings, documents, temp_gcs_path, index_resource_name):
    """
    Saves embeddings to a temporary GCS file and upserts them into Vector Search.
    """
    print(f"\n--- Step 3: Upserting to Vector Search ---")

    temp_jsonl_file_name = "embeddings.jsonl"
    with open(temp_jsonl_file_name, "w") as f:
        for i, embedding in enumerate(embeddings):
            data = {
                "id": str(uuid.uuid4()),
                "embedding": embedding,
                "restricts": [
                    {"namespace": "source", "allow": [documents[i].metadata.get("source", "")]}
                ]
            }
            f.write(json.dumps(data) + "\n")

    gcs_file_path = f"{temp_gcs_path}/{temp_jsonl_file_name}"
    print(f"Uploading temporary embeddings file to {gcs_file_path}...")
    
    fs = gcsfs.GCSFileSystem(project=PROJECT_ID)
    fs.put(temp_jsonl_file_name, gcs_file_path)

    my_index = aiplatform.MatchingEngineIndex(index_name=index_resource_name)
    
    gcs_folder = os.path.dirname(gcs_file_path)
    print(f"Triggering upsert operation from GCS folder: {gcs_folder}...")
    my_index.update_contents(contents_delta_uri=gcs_folder)
    
    os.remove(temp_jsonl_file_name)
    print("Upsert operation started. It may take some time for the index to reflect the changes.")

# --- Main Execution Block ---
if __name__ == "__main__":
    try:
        # Step 0: Initialize SDK
        # Because load_dotenv() ran, this automatically finds and uses your service account.
        print("Initializing Vertex AI SDK...")
        aiplatform.init(project=PROJECT_ID, location=REGION)
        print("SDK Initialized.")
        
        # Step 1: Load and Chunk
        chunked_documents = load_and_chunk_documents(GCS_SOURCE_URI, CHUNK_SIZE, CHUNK_OVERLAP)

        # Step 2: Generate Embeddings
        embeddings_list = generate_embeddings(chunked_documents)

        # Step 3: Upsert to Vector Search
        upsert_to_vector_search(embeddings_list, chunked_documents, TEMP_GCS_FOLDER, INDEX_RESOURCE_NAME)
        
        print("\n Simple ingestion flow completed successfully!")

    except Exception as e:
        print(f"\n An error occurred: {e}")