# ─────────────────────────────────────────────────────────────────────
# Week 6, Lesson 2: Long-Term Memory with Vector Databases
#
# We build a knowledge store that:
# 1. Stores past support tickets with their embeddings
# 2. Retrieves the most relevant past tickets for a new query
# 3. Persists across script restarts (unlike Lesson 1's RAM-only memory)
# ─────────────────────────────────────────────────────────────────────

import asyncio
import os
import sys
from dotenv import load_dotenv
from openai import AsyncOpenAI
import chromadb

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    print("ERROR: OPENAI_API_KEY not found in .env")
    sys.exit(1)

client = AsyncOpenAI()

# The embedding model — converts text into vectors
# text-embedding-3-small is cheap and fast, perfect for practice
# (text-embedding-3-large is more accurate but costs more — use in production)
EMBEDDING_MODEL = "text-embedding-3-small"


# ══════════════════════════════════════════════════════════════════════
# STEP 2A — Embedding helper function
# Converts any text into a vector (list of numbers)
# ══════════════════════════════════════════════════════════════════════
async def get_embedding(text: str) -> list[float]:
    """
    Sends text to OpenAI's embedding model.
    Returns a list of 1536 floating point numbers representing
    the semantic meaning of the text.
    """
    response = await client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    # The actual vector lives here
    return response.data[0].embedding


# ══════════════════════════════════════════════════════════════════════
# STEP 2B — Vector Memory Store
# Wraps ChromaDB with clean methods for our use case:
# storing and retrieving past support tickets
# ══════════════════════════════════════════════════════════════════════
class VectorMemoryStore:
    """
    Long-term memory backed by ChromaDB.
    
    Unlike Lesson 1's history list (which lives only in RAM),
    this data is written to disk in the chroma_db/ folder.
    Restart your script, the data is still there.
    """

    def __init__(self, collection_name: str = "support_tickets"):
        # PersistentClient saves data to disk in ./chroma_db/
        # Without this, ChromaDB would use in-memory mode and
        # lose everything when the script ends — defeating the
        # entire purpose of "long-term" memory
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")

        # A "collection" is like a table in a normal database
        # get_or_create_collection means: use it if it exists,
        # otherwise create it fresh
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        print(f"  [VectorStore] Connected to collection '{collection_name}' "
              f"({self.collection.count()} items currently stored)")

    async def add_ticket(self, ticket_id: str, text: str, metadata: dict):
        """
        Stores a single support ticket in long-term memory.
        
        ticket_id : unique identifier (e.g. "TICKET-001")
        text      : the actual ticket content to be searchable
        metadata  : extra structured info (customer, date, category)
        """
        # Step 1: Convert the text into a vector
        embedding = await get_embedding(text)

        # Step 2: Store in ChromaDB
        # ChromaDB needs 4 parallel lists: ids, embeddings, documents, metadatas
        # Even for ONE item, they must be wrapped in lists
        self.collection.add(
            ids=[ticket_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[metadata]
        )

        print(f"  [Stored] {ticket_id}: {text[:60]}...")

    async def search(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Finds the most semantically similar past tickets to the query.
        
        query : the new customer message to find matches for
        top_k : how many results to return (default 3)
        
        Returns a list of dicts with document text, metadata, and
        similarity distance (lower distance = more similar)
        """
        # Step 1: Convert the search query into a vector
        query_embedding = await get_embedding(query)

        # Step 2: Ask ChromaDB for the closest matching vectors
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        # Step 3: Reformat ChromaDB's nested response into clean dicts
        # ChromaDB returns results wrapped in extra lists (for batch queries)
        # Since we only sent 1 query, we unwrap the [0] index
        formatted_results = []
        for i in range(len(results["ids"][0])):
            formatted_results.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],   # lower = more similar
            })

        return formatted_results


# ══════════════════════════════════════════════════════════════════════
# DEMO — Populate with past tickets, then search
# ══════════════════════════════════════════════════════════════════════
async def populate_knowledge_base(store: VectorMemoryStore):
    """
    Simulates loading 8 past support tickets into long-term memory.
    In a real system, this would run once during setup, or whenever
    a ticket is closed — not every time the app starts.
    """
    print("\n" + "█" * 60)
    print("  POPULATING KNOWLEDGE BASE")
    print("█" * 60)

    past_tickets = [
        {
            "id": "TICKET-001",
            "text": "Customer reported transaction failed during checkout, "
                    "card was charged but order was not confirmed.",
            "metadata": {"category": "billing", "resolved": "true"}
        },
        {
            "id": "TICKET-002",
            "text": "App crashes immediately when user tries to upload a "
                    "profile picture larger than 5MB.",
            "metadata": {"category": "technical", "resolved": "true"}
        },
        {
            "id": "TICKET-003",
            "text": "Customer wants to know how to invite team members "
                    "and assign admin roles within the workspace.",
            "metadata": {"category": "general", "resolved": "true"}
        },
        {
            "id": "TICKET-004",
            "text": "Subscription was auto-renewed despite customer "
                    "cancelling it two days before the renewal date.",
            "metadata": {"category": "billing", "resolved": "false"}
        },
        {
            "id": "TICKET-005",
            "text": "Login page shows infinite spinner on Safari browser, "
                    "works fine on Chrome and Firefox.",
            "metadata": {"category": "technical", "resolved": "false"}
        },
        {
            "id": "TICKET-006",
            "text": "Customer asking about the difference between Pro "
                    "and Enterprise pricing plans.",
            "metadata": {"category": "general", "resolved": "true"}
        },
        {
            "id": "TICKET-007",
            "text": "Refund requested because customer was double charged "
                    "for the same invoice in the same billing cycle.",
            "metadata": {"category": "billing", "resolved": "true"}
        },
        {
            "id": "TICKET-008",
            "text": "API returning 429 rate limit errors even though "
                    "customer is well under their plan's request quota.",
            "metadata": {"category": "technical", "resolved": "false"}
        },
    ]

    for ticket in past_tickets:
        await store.add_ticket(
            ticket_id=ticket["id"],
            text=ticket["text"],
            metadata=ticket["metadata"]
        )


async def demo_search(store: VectorMemoryStore):
    """
    Runs new customer queries against our knowledge base
    to demonstrate semantic search in action.
    """
    print("\n" + "█" * 60)
    print("  SEMANTIC SEARCH DEMO")
    print("█" * 60)

    test_queries = [
        "My payment didn't go through but I still got charged",
        "The app keeps closing when I try to change my photo",
        "How do I add my colleagues to the team?",
        "Getting too many requests error from the API",
    ]

    for query in test_queries:
        print(f"\n  Query: \"{query}\"")
        print("  " + "-" * 56)

        results = await store.search(query, top_k=2)

        for r in results:
            similarity_pct = round((1 - r["distance"]) * 100, 1)
            print(f"  → [{r['id']}] similarity={similarity_pct}% "
                  f"category={r['metadata']['category']}")
            print(f"    \"{r['text'][:80]}...\"")


async def main():
    # Initialize the vector store (connects to or creates chroma_db/)
    store = VectorMemoryStore(collection_name="support_tickets")

    # Only populate if the collection is empty
    # This prevents duplicate entries if you run the script multiple times
    if store.collection.count() == 0:
        await populate_knowledge_base(store)
    else:
        print(f"\n  Knowledge base already has {store.collection.count()} "
              f"tickets — skipping population")

    # Run semantic search demo
    await demo_search(store)

    print("\n\n📊 Key Takeaway")
    print("=" * 60)
    print("  Notice: NONE of the queries used the exact same words")
    print("  as the stored tickets, yet the correct matches were found.")
    print("  This is semantic search — finding by MEANING, not keywords.")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())