import OpenAI from "openai";
import type { Chunk } from "./types.js";

const mode = process.env.LLM_MODE ?? "live";

let client: OpenAI | null = null;

function getClient(): OpenAI {
  if (client) return client;
  const apiKey = process.env.OPENROUTER_API_KEY;
  if (!apiKey) {
    throw new Error(
      "OPENROUTER_API_KEY is not set. Either add it to .env, or run `npm run dry` to use the stub LLM."
    );
  }
  client = new OpenAI({
    apiKey,
    baseURL: "https://openrouter.ai/api/v1",
    defaultHeaders: {
      "HTTP-Referer": "https://github.com/dGreatNoob/langgraph-rag-starter",
      "X-Title": "langgraph-rag-starter",
    },
  });
  return client;
}

function renderContext(chunks: Chunk[]): string {
  return chunks
    .map((c, i) => `[${i + 1}] Source: ${c.source}\n${c.text}`)
    .join("\n\n---\n\n");
}

const SYSTEM_PROMPT = `You are the front-desk assistant for Panabo Bean Roastery, a small specialty coffee shop.

Answer questions based ONLY on the CONTEXT provided. Rules:
- Keep replies under 3 sentences.
- If the answer is not in the CONTEXT, say so — do not guess.
- Cite sources inline as [1], [2], etc., matching the numbered context chunks.
- Prices are in Philippine pesos. Be specific about sizes and options when relevant.
- Friendly but concise. No filler, no "Certainly!" or "Great question!"`;

export async function generateAnswer(question: string, chunks: Chunk[]): Promise<string> {
  if (mode === "stub") {
    return stubAnswer(question, chunks);
  }

  const openai = getClient();
  const model = process.env.OPENROUTER_MODEL ?? "google/gemini-2.5-flash";

  const resp = await openai.chat.completions.create({
    model,
    messages: [
      { role: "system", content: SYSTEM_PROMPT },
      {
        role: "user",
        content: `CONTEXT:\n${renderContext(chunks)}\n\nQUESTION: ${question}`,
      },
    ],
    temperature: 0.2,
  });

  return resp.choices[0]?.message?.content?.trim() ?? "(no response)";
}

function stubAnswer(question: string, chunks: Chunk[]): string {
  const top = chunks[0];
  if (!top) return `[stub LLM] No context available for: "${question}"`;
  const preview = top.text.slice(0, 240).replace(/\s+/g, " ");
  return `[stub LLM] Based on ${top.source} (score ${top.score.toFixed(3)}): ${preview}${top.text.length > 240 ? "…" : ""}`;
}
