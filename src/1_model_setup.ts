import { getChatModel, logLangSmithStatus } from "./config.js";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { fileURLToPath } from "url";

/**
 * Demo 1: Model Setup, Prompt Templates, LCEL Chains, and Streaming
 * 
 * What this demonstrates:
 * 1. Model Connection: How to initialize a model provider (Gemini/OpenAI) using LangChain.
 * 2. Prompt Templates: Reusable prompt structures separating system instructions from user inputs.
 * 3. LangChain Expression Language (LCEL): Declarative chaining using the `.pipe()` operator.
 * 4. Streaming: Streaming the model output chunk-by-chunk for interactive real-time UX.
 */
export async function runModelDemo() {
  console.log("\n=======================================================");
  console.log("🚀 DEMO 1: Model Setup, Prompt Templates, & LCEL Chains");
  console.log("=======================================================\n");

  // Print LangSmith Status so users know if tracing is active
  logLangSmithStatus();

  try {
    // 1. Initialize the chat model (defaults to Gemini/OpenAI based on environment variables)
    console.log("🛠️  Initializing the LLM...");
    const model = getChatModel();
    console.log(`✅ LLM successfully initialized using model: ${(model as any).model || (model as any).modelName || "selected provider"}\n`);

    // 2. Define a reusable Prompt Template
    // Prompt templates format user inputs into a structured message list (System, Human, AI)
    console.log("📝 Creating a Chat Prompt Template...");
    const prompt = ChatPromptTemplate.fromMessages([
      [
        "system",
        "You are an energetic, fun AI Coding Coach. Explain technical concepts in a concise, " +
        "encouraging manner, using analogies and emojis. Keep answers under 3 paragraphs."
      ],
      ["human", "Explain what the {concept} is in software engineering."]
    ]);
    console.log("✅ Prompt template defined.\n");

    // 3. Create a simple chain using LangChain Expression Language (LCEL)
    // LCEL chains components together: prompt -> LLM -> output parser.
    // The StringOutputParser extracts the text content from the LLM's raw message response.
    console.log("🔗 Linking components into an LCEL Chain (prompt.pipe(model).pipe(outputParser))...");
    const parser = new StringOutputParser();
    const chain = prompt.pipe(model).pipe(parser);
    console.log("✅ Chain successfully composed.\n");

    // 4. Invoke the chain directly
    const concept = "LCEL (LangChain Expression Language)";
    console.log(`💬 Invoking chain for concept: "${concept}"...`);
    
    // We pass inputs as an object matching the placeholders in our template
    const response = await chain.invoke({ concept });
    
    console.log("\n--- Chain Output Response ---");
    console.log(response);
    console.log("-----------------------------\n");

    // 5. Demonstrate Streaming
    // Streaming is essential for LLM applications to reduce perceived latency.
    console.log("🌊 Demonstrating Streaming Output...");
    const streamConcept = "Recursion";
    console.log(`💬 Streaming prompt for: "${streamConcept}"...\n`);

    const stream = await chain.stream({ concept: streamConcept });

    process.stdout.write("Streaming: ");
    for await (const chunk of stream) {
      process.stdout.write(chunk);
    }
    console.log("\n\n✅ Streaming demo completed!");

  } catch (error: any) {
    console.error("❌ Error running Demo 1:", error.message);
    console.log("\n💡 Help: Check your .env file and ensure you have set the appropriate API keys.");
  }
}

// Allow running this script directly from terminal (e.g. `npx tsx src/1_model_setup.ts`)
if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  runModelDemo();
}
