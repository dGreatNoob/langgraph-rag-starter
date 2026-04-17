import { Annotation, StateGraph, START, END } from "@langchain/langgraph";
import { retrieve } from "./retriever.js";
import { generateAnswer } from "./llm.js";
import type { Chunk, Grade } from "./types.js";

/**
 * Graph state.
 *
 * Each channel uses a last-write-wins reducer (the default). The `retrievedDocs`
 * channel uses an explicit reducer to make the pattern obvious — swap this for
 * `concat` if you have nodes that contribute additional docs in parallel.
 */
const AgentState = Annotation.Root({
  question: Annotation<string>,
  retrievedDocs: Annotation<Chunk[]>({
    reducer: (_prev, next) => next,
    default: () => [],
  }),
  grade: Annotation<Grade>,
  answer: Annotation<string>,
});

type State = typeof AgentState.State;

const threshold = Number(process.env.RETRIEVAL_THRESHOLD ?? "0.05");

async function retrieveNode(state: State): Promise<Partial<State>> {
  const docs = await retrieve(state.question, 3);
  console.log(`\n[retrieve] top ${docs.length} chunks:`);
  for (const d of docs) {
    console.log(`  - ${d.source} (score ${d.score.toFixed(3)})`);
  }
  return { retrievedDocs: docs };
}

function gradeNode(state: State): Partial<State> {
  const top = state.retrievedDocs[0];
  const grade: Grade = top && top.score >= threshold ? "sufficient" : "insufficient";
  console.log(`[grade] ${grade} (top score ${top?.score.toFixed(3) ?? "n/a"}, threshold ${threshold})`);
  return { grade };
}

async function generateNode(state: State): Promise<Partial<State>> {
  const answer = await generateAnswer(state.question, state.retrievedDocs);
  return { answer };
}

function refuseNode(_state: State): Partial<State> {
  return {
    answer:
      "I don't have information on that in our knowledge base. Please call us at the café or try rephrasing your question.",
  };
}

function routeFromGrade(state: State): "generate" | "refuse" {
  return state.grade === "sufficient" ? "generate" : "refuse";
}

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
