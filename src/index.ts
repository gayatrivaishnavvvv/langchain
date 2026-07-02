import * as readline from "readline/promises";
import { stdin as input, stdout as output } from "process";
import { runModelDemo } from "./1_model_setup.js";
import { runMemoryDemo } from "./2_memory.js";
import { runRagDemo } from "./3_rag.js";
import { runAgentDemo } from "./4_agent.js";
import { fileURLToPath } from "url";

/**
 * Main Interactive CLI Entry Point
 * 
 * This CLI allows students and developers to run each tutorial module independently 
 * and observe the inputs, outputs, and console logs.
 */
async function main() {
  const rl = readline.createInterface({ input, output });

  console.log("\x1b[35m%s\x1b[0m", "=========================================================");
  console.log("\x1b[35m%s\x1b[0m", "🚀 WELCOME TO THE LANGCHAIN TYPESCRIPT FUNDAMENTALS DEMO 🚀");
  console.log("\x1b[35m%s\x1b[0m", "=========================================================");
  console.log("This educational playground demonstrates core LLM engineering patterns.");
  
  try {
    let active = true;
    while (active) {
      console.log("\nPlease choose a module to execute:");
      console.log("\x1b[33m[1]\x1b[0m Demo 1: Model Setup, Prompt Templates, & LCEL Chains (Streaming)");
      console.log("\x1b[33m[2]\x1b[0m Demo 2: Conversation Memory & Session-Isolated Chat History");
      console.log("\x1b[33m[3]\x1b[0m Demo 3: Context Retrieval (RAG) using In-Memory Vector Store");
      console.log("\x1b[33m[4]\x1b[0m Demo 4: Tool-Calling Agent & Executor (Evacuation Telemetry)");
      console.log("\x1b[33m[5]\x1b[0m Run All Demos sequentially");
      console.log("\x1b[31m[q]\x1b[0m Exit");
      
      const choice = (await rl.question("\nEnter choice (1-5, q): ")).trim().toLowerCase();

      switch (choice) {
        case "1":
          await runModelDemo();
          break;
        case "2":
          await runMemoryDemo();
          break;
        case "3":
          await runRagDemo();
          break;
        case "4":
          await runAgentDemo();
          break;
        case "5":
          console.log("\n🎬 Running all demos in order...");
          await runModelDemo();
          console.log("\n--- Press Enter to continue to Demo 2 ---");
          await rl.question("");
          await runMemoryDemo();
          console.log("\n--- Press Enter to continue to Demo 3 ---");
          await rl.question("");
          await runRagDemo();
          console.log("\n--- Press Enter to continue to Demo 4 ---");
          await rl.question("");
          await runAgentDemo();
          break;
        case "q":
        case "quit":
        case "exit":
          console.log("\n👋 Exiting playground. Happy Coding!");
          active = false;
          break;
        default:
          console.log("\x1b[31m%s\x1b[0m", "❌ Invalid choice. Please enter a number between 1 and 5, or 'q' to quit.");
      }
      
      if (active && choice !== "5") {
        console.log("\n---------------------------------------------------------");
        await rl.question("Press Enter to return to main menu...");
      }
    }
  } catch (error: any) {
    console.error("An error occurred in main menu:", error);
  } finally {
    rl.close();
  }
}

// Check if run directly
if (process.argv[1] && (fileURLToPath(import.meta.url) === process.argv[1] || process.argv[1].endsWith("index.ts"))) {
  main();
}
export { main };
