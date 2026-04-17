import { readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import type { Chunk } from "./types.js";

const KNOWLEDGE_DIR = new URL("../knowledge", import.meta.url).pathname;

const STOP_WORDS = new Set([
  "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be",
  "been", "being", "have", "has", "had", "do", "does", "did", "will", "would",
  "could", "should", "may", "might", "must", "shall", "can", "of", "in", "on",
  "at", "to", "for", "with", "by", "from", "as", "it", "its", "this", "that",
  "these", "those", "i", "you", "he", "she", "we", "they", "what", "which",
  "who", "when", "where", "why", "how", "not", "no",
]);

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .split(/\s+/)
    .filter((t) => t.length > 1 && !STOP_WORDS.has(t));
}

function chunkMarkdown(source: string, text: string): Chunk[] {
  const sections = text.split(/\n(?=##\s)/);
  return sections
    .map((section) => section.trim())
    .filter((section) => section.length > 0)
    .map((section) => ({ source, text: section, score: 0 }));
}

let cache: Chunk[] | null = null;

async function loadChunks(): Promise<Chunk[]> {
  if (cache) return cache;

  const files = await readdir(KNOWLEDGE_DIR);
  const chunks: Chunk[] = [];

  for (const file of files) {
    if (!file.endsWith(".md")) continue;
    const content = await readFile(join(KNOWLEDGE_DIR, file), "utf8");
    chunks.push(...chunkMarkdown(file, content));
  }

  cache = chunks;
  return chunks;
}

/**
 * Score chunks against a query using token-overlap with IDF weighting.
 *
 * Keeping this deliberately simple and embedding-free:
 * the goal is to show the LangGraph orchestration pattern
 * without locking the demo to any specific vector store or embedding API.
 * Swap `scoreChunk` with a real vector lookup for production use.
 */
function scoreChunk(queryTokens: string[], chunkTokens: string[], idf: Map<string, number>): number {
  const chunkSet = new Set(chunkTokens);
  let score = 0;
  for (const token of queryTokens) {
    if (chunkSet.has(token)) score += idf.get(token) ?? 0;
  }
  return score / Math.max(queryTokens.length, 1);
}

export async function retrieve(question: string, topK = 3): Promise<Chunk[]> {
  const chunks = await loadChunks();
  if (chunks.length === 0) return [];

  const queryTokens = tokenize(question);
  if (queryTokens.length === 0) return [];

  const docFreq = new Map<string, number>();
  for (const chunk of chunks) {
    const unique = new Set(tokenize(chunk.text));
    for (const token of unique) {
      docFreq.set(token, (docFreq.get(token) ?? 0) + 1);
    }
  }

  const idf = new Map<string, number>();
  for (const [token, freq] of docFreq) {
    idf.set(token, Math.log((chunks.length + 1) / (freq + 1)) + 1);
  }

  const scored = chunks.map((chunk) => ({
    ...chunk,
    score: scoreChunk(queryTokens, tokenize(chunk.text), idf),
  }));

  return scored.sort((a, b) => b.score - a.score).slice(0, topK);
}
