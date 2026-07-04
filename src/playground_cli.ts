import * as readline from "readline/promises";
import { stdin as input, stdout as output } from "process";
import { runPipelineDemo } from "./model_pipeline.js";
import { runHistoryManagerDemo } from "./chat_history_manager.js";
import { runRetrieverDemo } from "./document_retriever.js";
import { runOperationsAgentDemo } from "./operations_agent.js";
import { fileURLToPath } from "url";

/**
 * Interactive Playground CLI Entry Point
 */
async function main() {
  const rl = readline.createInterface({ input, output });

  console.log("\x1b[35m%s\x1b[0m", "=========================================================");
  console.log("\x1b[35m%s\x1b[0m", "🤖 WELCOME TO THE LANGCHAIN CORE TS PLAYGROUND 🤖");
  console.log("\x1b[35m%s\x1b[0m", "=========================================================");
  console.log("This custom environment deconstructs state-of-the-art LLM engineering flows.");
  
  try {
    let active = true;
    while (active) {
      console.log("\nPlease choose a module to execute:");
      console.log("\x1b[33m[1]\x1b[0m Demo 1: Core Prompts, Chains, & Custom LLM Outputs (Streaming)");
      console.log("\x1b[33m[2]\x1b[0m Demo 2: Research Session History & Memory Isolation");
      console.log("\x1b[33m[3]\x1b[0m Demo 3: Context Retrieval (RAG) with In-Memory Indexing");
      console.log("\x1b[33m[4]\x1b[0m Demo 4: Operations Agent with Tool Selection and Safety Actions");
      console.log("\x1b[33m[5]\x1b[0m Run All Demos in sequential order");
      console.log("\x1b[31m[q]\x1b[0m Exit");
      
      const choice = (await rl.question("\nEnter choice (1-5, q): ")).trim().toLowerCase();

      switch (choice) {
        case "1":
          await runPipelineDemo();
          break;
        case "2":
          await runHistoryManagerDemo();
          break;
        case "3":
          await runRetrieverDemo();
          break;
        case "4":
          await runOperationsAgentDemo();
          break;
        case "5":
          console.log("\n🎬 Executing all playground demos in order...");
          await runPipelineDemo();
          console.log("\n--- Press Enter to continue to Demo 2 ---");
          await rl.question("");
          await runHistoryManagerDemo();
          console.log("\n--- Press Enter to continue to Demo 3 ---");
          await rl.question("");
          await runRetrieverDemo();
          console.log("\n--- Press Enter to continue to Demo 4 ---");
          await rl.question("");
          await runOperationsAgentDemo();
          break;
        case "q":
        case "quit":
        case "exit":
          console.log("\n👋 Exiting playground. Happy Coding!");
          active = false;
          break;
        default:
          console.log("\x1b[31m%s\x1b[0m", "❌ Invalid choice. Please specify a value between 1 and 5, or 'q' to exit.");
      }
      
      if (active && choice !== "5") {
        console.log("\n---------------------------------------------------------");
        await rl.question("Press Enter to return to main menu...");
      }
    }
  } catch (error: any) {
    console.error("An error occurred in main menu execution:", error);
  } finally {
    rl.close();
  }
}

if (process.argv[1] && (fileURLToPath(import.meta.url) === process.argv[1] || process.argv[1].endsWith("playground_cli.ts"))) {
  main();
}
export { main };
