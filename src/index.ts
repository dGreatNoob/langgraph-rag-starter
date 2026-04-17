import "dotenv/config";
import { agent } from "./graph.js";

function getQuestion(): string {
  const argv = process.argv.slice(2).join(" ").trim();
  if (argv) return argv;
  return "What are your hours on Sunday?";
}

async function main() {
  const question = getQuestion();
  console.log(`\n> ${question}`);

  const result = await agent.invoke({ question });

  console.log(`\n[answer]\n${result.answer}\n`);
}

main().catch((err) => {
  console.error("\nError:", err instanceof Error ? err.message : err);
  process.exit(1);
});
