# langgraph-rag-starter

> Minimal **LangGraph.js** RAG agent. `retrieve → grade → generate | refuse`. TypeScript, zero embeddings required, runs in 30 seconds with no API key.

```
[question]
    │
    ▼
┌─────────────┐
│  retrieve   │  → top-k chunks (TF-IDF keyword overlap)
└─────┬───────┘
      ▼
┌─────────────┐
│    grade    │  → is top score ≥ threshold?
└─────┬───────┘
      │
      ├── sufficient ──► ┌─────────────┐
      │                  │  generate   │ → LLM answers with citations
      │                  └─────┬───────┘
      │                        ▼
      └── insufficient ──► ┌─────────────┐   END
                           │   refuse    │ → canned fallback
                           └─────┬───────┘
                                 ▼
                                END
```

## Why this exists

Most RAG examples are either trivial one-liners with `RetrievalQAChain` or a 20-file monster with a vector DB you have to set up. This is the middle ground: a real **LangGraph state machine** with conditional routing, embedding-free retrieval so it works offline, and a stub LLM so it runs with `npm install && npm run dry` — no keys, no accounts, no waiting.

Use it as a starting point when you want to:

- See the modern `Annotation.Root` + `StateGraph` + `addConditionalEdges` pattern in a file small enough to read in one sitting.
- Demo an agentic RAG flow in an interview or workshop without signing up for anything.
- Fork it and swap the retriever for `pgvector`, Pinecone, Chroma, or Supabase without rewriting the graph.

## Quick start

```bash
git clone https://github.com/dGreatNoob/langgraph-rag-starter.git
cd langgraph-rag-starter
npm install

# No API key needed — stub LLM echoes the top retrieved chunk
npm run dry -- "What time do you close on weekdays?"

# Or with a real LLM via OpenRouter
cp .env.example .env      # add OPENROUTER_API_KEY
npm run ask -- "Do you have decaf and how much does it cost?"
```

### Example output (stub mode)

```
> What time do you close on weekdays?

[retrieve] top 3 chunks:
  - hours.md (score 1.175)
  - faq.md (score 0.000)
  - faq.md (score 0.000)
[grade] sufficient (top score 1.175, threshold 0.05)

[answer]
[stub LLM] Based on hours.md (score 1.175): # Hours
Panabo Bean Roastery is open Monday through Saturday, from 7:00 AM to 8:00 PM...
```

### Example output (refuse path)

```
> What is the capital of France?

[retrieve] top 3 chunks:
  - faq.md (score 0.000)
  - faq.md (score 0.000)
  - faq.md (score 0.000)
[grade] insufficient (top score 0.000, threshold 0.05)

[answer]
I don't have information on that in our knowledge base.
Please call us at the café or try rephrasing your question.
```

## How it works

### 1. State

```ts
const AgentState = Annotation.Root({
  question: Annotation<string>,
  retrievedDocs: Annotation<Chunk[]>({
    reducer: (_prev, next) => next,
    default: () => [],
  }),
  grade: Annotation<Grade>,
  answer: Annotation<string>,
});
```

### 2. Graph

```ts
export const agent = new StateGraph(AgentState)
  .addNode("retrieve", retrieveNode)
  .addNode("gradeRetrieval", gradeNode)
  .addNode("generate", generateNode)
  .addNode("refuse", refuseNode)
  .addEdge(START, "retrieve")
  .addEdge("retrieve", "gradeRetrieval")
  .addConditionalEdges("gradeRetrieval", routeFromGrade, {
    generate: "generate",
    refuse: "refuse",
  })
  .addEdge("generate", END)
  .addEdge("refuse", END)
  .compile();
```

The conditional edge is the point. In a plain chain, a weak retrieval still produces a hallucinated answer. Here, `gradeRetrieval` inspects the top score and routes to **either** `generate` **or** `refuse`. No hallucinations for out-of-domain questions.

### 3. Retrieval

`src/retriever.ts` splits each markdown file by `##` sections and scores them against the query using token overlap with IDF weighting — a BM25-lite approach that's deliberately embedding-free. For production: replace the `retrieve()` function body with a call to your vector store. The rest of the graph doesn't change.

### 4. Generation

`src/llm.ts` talks to any OpenAI-compatible endpoint via OpenRouter. Default model is `google/gemini-2.5-flash` (cheap, fast); swap via `OPENROUTER_MODEL`. In `LLM_MODE=stub`, no network call is made — useful for CI, demos, and offline dev.

## Project structure

```
langgraph-rag-starter/
├── knowledge/              Sample knowledge base (markdown)
│   ├── hours.md
│   ├── menu.md
│   ├── location.md
│   ├── policies.md
│   └── faq.md
├── src/
│   ├── index.ts            CLI entry
│   ├── graph.ts            LangGraph state machine — the whole pattern is here
│   ├── retriever.ts        Embedding-free retrieval over markdown files
│   ├── llm.ts              OpenRouter client + stub LLM
│   └── types.ts
├── .env.example
└── package.json
```

## Swap points

Everything below is a drop-in replacement — the graph doesn't care:

| Component | Swap to |
|---|---|
| Retrieval in `retriever.ts` | `pgvector`, Supabase, Pinecone, Chroma, Weaviate |
| LLM in `llm.ts` | Anthropic, OpenAI direct, Bedrock, local Ollama |
| Knowledge source | PDF chunker, web scraper, DB dump |
| `grade` logic | LLM-as-a-judge scoring instead of score threshold |
| Add a node | `reformulateQuery`, `selfCritique`, `humanReview` |

## Node 20+

Requires Node 20 or newer. ESM-only. Uses `tsx` to run TypeScript directly — no build step.

## License

MIT. Fork it, rip out what you need.
