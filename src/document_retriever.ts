import { initializeChatModel, initializeEmbeddings, displayLangSmithTelemetry } from "./env_config.js";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { Document } from "@langchain/core/documents";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { RunnablePassthrough, RunnableSequence } from "@langchain/core/runnables";
import { fileURLToPath } from "url";

/**
 * Document Retriever Demo: Retrieval-Augmented Generation (RAG) Flow
 */
export async function runRetrieverDemo() {
  console.log("\n=======================================================");
  console.log("📚 RETRIEVER DEMO: Retrieval-Augmented Generation (RAG)");
  console.log("=======================================================\n");

  displayLangSmithTelemetry();

  try {
    console.log("📄 Loading internal operations manuals...");
    const engineeringManualData = [
      `ThermoFlux-800 is a premium thermal-conductive coolant sealant developed by Aether Fusion Systems. It is engineered to control thermal anomalies and regulate high-energy plasma chambers.`,
      `ThermoFlux-800 must be applied in a strict three-phase injection sequence: First, apply the Thermal Primer (base). Second, inject the Active Coolant layer. Finally, coat with the Protective Sealant. Each phase requires exactly 6 hours of settling time before executing the subsequent phase.`,
      `Operational temperature bounds: ThermoFlux-800 is applicable to reactor surfaces between 15 degrees Celsius and 45 degrees Celsius. Once cured, the sealant operates safely in thermal conditions up to 800 degrees Celsius. Do not apply ThermoFlux-800 if surfaces exceed 45 degrees Celsius, as structural degradation of the sealant will occur.`,
      `Monitoring and Diagnostics: The ThermoFlux-800 core console features a safety alert light. An amber light indicates a minor thermal fluctuation; this requires periodic logging but no immediate shutdown. A flashing red light indicates a containment seal failure. If a flashing red light occurs, immediately evacuate the core chamber and initiate reactor shutdown.`
    ];

    const docs = engineeringManualData.map((text, idx) => 
      new Document({ 
        pageContent: text, 
        metadata: { source: "thermoflux-operations-manual.txt", section: idx + 1 } 
      })
    );
    console.log(`✅ Loaded ${docs.length} sections from the operations manual.\n`);

    console.log("✂️  Dividing text documentation into chunks...");
    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: 160,
      chunkOverlap: 25
    });
    const splitDocs = await splitter.splitDocuments(docs);
    console.log(`✅ Documentation split into ${splitDocs.length} chunks.\n`);

    console.log("🧠 Creating embeddings and populating MemoryVectorStore database...");
    const embeddingEngine = initializeEmbeddings();
    const dbVectorStore = await MemoryVectorStore.fromDocuments(splitDocs, embeddingEngine);
    console.log("✅ Vector database populated successfully.\n");

    // Fetch the top 2 matching chunks
    const dataRetriever = dbVectorStore.asRetriever({ k: 2 });

    console.log("📝 Writing RAG Prompt Template...");
    const ragPrompt = ChatPromptTemplate.fromTemplate(`You are an Aether Fusion Systems Operations Specialist. Answer the question based ONLY on the provided context details. If the information is not contained in the context, respond with "I cannot locate the answer within the current operations manual."

Context:
{context}

Question: {question}

Specialist Answer:`);

    console.log("🔗 Connecting RAG pipeline...");
    const lowTempModel = initializeChatModel(0.1); // low temperature for precise factual alignment

    const formatDocs = (documents: Document[]): string => {
      return documents.map(d => `- [Doc Source: ${d.metadata.source}] ${d.pageContent}`).join("\n\n");
    };

    const ragPipeline = RunnableSequence.from([
      {
        context: dataRetriever.pipe(formatDocs),
        question: new RunnablePassthrough()
      },
      ragPrompt,
      lowTempModel,
      new StringOutputParser()
    ]);
    console.log("✅ RAG Chain composed.\n");

    console.log("💬 --- Launching Queries ---");

    // Query 1: Fact finding
    const q1 = "What is the settling time required between coolant application phases?";
    console.log(`Question 1: "${q1}"`);
    console.log("🤖 Generating response from database context...");
    const answer1 = await ragPipeline.invoke(q1);
    console.log(`Answer 1:\n${answer1}\n`);

    // Query 2: Safety instructions
    const q2 = "What action is required if the safety alert light is flashing red?";
    console.log(`Question 2: "${q2}"`);
    console.log("🤖 Generating response from database context...");
    const answer2 = await ragPipeline.invoke(q2);
    console.log(`Answer 2:\n${answer2}\n`);

    // Query 3: Out-of-bounds safety check
    const q3 = "Can I apply ThermoFlux-800 to a reactor tube operating at 95 degrees Celsius?";
    console.log(`Question 3: "${q3}"`);
    console.log("🤖 Generating response from database context...");
    const answer3 = await ragPipeline.invoke(q3);
    console.log(`Answer 3:\n${answer3}\n`);

    // Query 4: Hallucination block query
    const q4 = "What is the commercial price of ThermoFlux-800 coolant?";
    console.log(`Question 4: "${q4}"`);
    console.log("🤖 Generating response from database context...");
    const answer4 = await ragPipeline.invoke(q4);
    console.log(`Answer 4:\n${answer4}\n`);

    console.log("✅ Retriever RAG demo completed!");

  } catch (error: any) {
    console.error("❌ Execution Error in RAG Demo:", error.message);
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  runRetrieverDemo();
}
