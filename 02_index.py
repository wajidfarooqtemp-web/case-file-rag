# Read and write the chunk data.
import json
from pathlib import Path

# NumPy stores and compares lists of numbers.
import numpy as np

# FastEmbed makes text embeddings using ONNX Runtime, not PyTorch.
from fastembed import TextEmbedding


# The model that turns text into number patterns.
EMBED_MODEL = "snowflake/snowflake-arctic-embed-m"

# Instruction required before questions for this model.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_chunks(path="chunks.jsonl"):
    # Read the chunks file. Each line is one chunk written as JSON.
    lines = Path(path).read_text(encoding="utf-8").splitlines()

    # Turn each JSON line into a Python dictionary.
    return [json.loads(line) for line in lines]


def embed(model, texts):
    # Convert each text into a vector, which is a list of numbers.
    # FastEmbed returns a generator, so list(...) collects the vectors.
    vectors = np.array(list(model.embed(texts)), dtype="float32")

    # Scale each vector to unit length so their similarity can be compared.
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


# Run this section when we execute: python 02_index.py
if __name__ == "__main__":

    # Load the chunks created in Step 8.
    chunks = load_chunks()

    # Load FastEmbed and its model.
    # On the first run, the model is downloaded.
    print(f"Loading model {EMBED_MODEL} (first run downloads it)...")
    model = TextEmbedding(model_name=EMBED_MODEL)

    # Turn every chunk into a vector.
    print(f"Embedding {len(chunks)} chunks...")
    vectors = embed(model, [chunk["text"] for chunk in chunks])

    # Save the vectors in this file.
    # Their order matches the chunks in chunks.jsonl.
    np.save("vectors.npy", vectors)

    # Print the array shape: chunks × numbers per vector.
    print(
        f"Saved vectors.npy. Shape: {vectors.shape} "
        f"({vectors.shape[0]} chunks x {vectors.shape[1]} numbers each)"
    )

    # Try two questions to check whether relevant chunks are found.
    for question in [
        "Was a show cause notice ever served?",
        "What did the 8 April feedback say?",
    ]:
        # Turn the question into a vector, with the model's required instruction.
        question_vector = embed(
            model,
            [QUERY_PREFIX + question],
        )[0]

        # Compare the question vector with all chunk vectors.
        # Higher score means a closer match.
        scores = vectors @ question_vector

        # Find the positions of the three highest scores.
        top = np.argsort(-scores)[:3]

        # Print each matching chunk's score, section, page, and opening text.
        print(f"\nQUESTION: {question}")
        for i in top:
            chunk = chunks[i]
            print(
                f"  score {scores[i]:.3f} | "
                f"{chunk['part']} p{chunk['page_start']} | "
                f"{chunk['text'][:110]!r}"
            )