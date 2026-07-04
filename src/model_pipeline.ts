import { initializeChatModel, displayLangSmithTelemetry } from "./env_config.js";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { fileURLToPath } from "url";

/**
 * Pipeline Demo: Model Connection, Custom Prompts, Chaining, and Chunk-by-Chunk Streaming
 */
export async function runPipelineDemo() {
  console.log("\n=======================================================");
  console.log("🛠️  PIPELINE DEMO: LLM Setup, Custom Prompts, & LCEL Chains");
  console.log("=======================================================\n");

  displayLangSmithTelemetry();

  try {
    console.log("⚙️  Spawning LLM chat model instance...");
    const model = initializeChatModel();
    console.log(`✅ Chat model initialized: ${(model as any).model || (model as any).modelName || "active provider"}\n`);

    console.log("📝 Configuring Chat Prompt template...");
    const prompt = ChatPromptTemplate.fromMessages([
      [
        "system",
        "You are an expert Technology Concept Synthesizer. Explain the requested concept " +
        "in a structured, professional, and clear manner, utilizing formatting like bullet " +
        "points and bold text where appropriate. Keep answers under 3 paragraphs."
      ],
      ["human", "Deconstruct the core architectural elements of the software concept '{concept}'."]
    ]);
    console.log("✅ Custom prompt template registered.\n");

    console.log("🔗 Combining components into an LCEL Chain flow...");
    const parser = new StringOutputParser();
    const pipelineChain = prompt.pipe(model).pipe(parser);
    console.log("✅ LCEL Chain configured.\n");

    const concept = "LangChain Core Architecture";
    console.log(`💬 Executing chain for concept: "${concept}"...`);
    const response = await pipelineChain.invoke({ concept });
    
    console.log("\n--- Synthesized Concept Output ---");
    console.log(response);
    console.log("----------------------------------\n");

    console.log("🌊 Activating Asynchronous Output Streaming...");
    const streamConcept = "Asynchronous Streaming in Node.js";
    console.log(`💬 Streaming chunks for: "${streamConcept}"...\n`);

    const chunkStream = await pipelineChain.stream({ concept: streamConcept });

    process.stdout.write("Stream Output: ");
    for await (const chunk of chunkStream) {
      process.stdout.write(chunk);
    }
    console.log("\n\n✅ Stream demonstration finished successfully!");

  } catch (error: any) {
    console.error("❌ Execution Error in Pipeline Demo:", error.message);
    console.log("\n💡 Trouble-shooting tip: Verify your .env setup and API key configurations.");
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  runPipelineDemo();
}
