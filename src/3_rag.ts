import { getChatModel, getEmbeddingsModel, logLangSmithStatus } from "./config.js";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { Document } from "@langchain/core/documents";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { RunnablePassthrough, RunnableSequence } from "@langchain/core/runnables";
import { fileURLToPath } from "url";

/**
 * Demo 3: Context Management & Retrieval-Augmented Generation (RAG)
 * 
 * What this demonstrates:
 * 1. Document Preparation: Creating mock raw text sources representing internal company data.
 * 2. Text Splitting: Using RecursiveCharacterTextSplitter to split text into manageable, semantic chunks.
 * 3. Text Embeddings: Using an Embedding Model to convert text chunks into numerical vectors.
 * 4. Vector Storage: Storing embeddings in an in-memory MemoryVectorStore for fast semantic lookup.
 * 5. Retrieval: Performing similarity search to extract relevant documents based on user questions.
 * 6. RAG LCEL Chain: Orchestrating the flow (Question -> Retrieve Context -> Fill Prompt -> LLM Generation) in a clean, declarative chain.
 */
export async function runRagDemo() {
  console.log("\n=======================================================");
  console.log("📚 DEMO 3: Retrieval-Augmented Generation (RAG)");
  console.log("=======================================================\n");

  logLangSmithStatus();

  try {
    // 1. Define our proprietary knowledge base (fictional product documentation)
    console.log("📄 Loading internal documentation...");
    const rawDocumentation = [
      `GraviShield-500 is a high-performance electromagnetic shielding coating developed by Antigravity Corp. It is designed to block electromagnetic interference (EMI) in sensitive research chambers.`,
      `GraviShield-500 must be applied in a strict three-layer application sequence: First, apply the Primer coat (base). Second, apply the Active Shielding coat. Finally, apply the Protective Finish coat. Each layer requires exactly 4 hours of curing time before applying the next layer.`,
      `Temperature constraints: GraviShield-500 should only be applied to surfaces between 10 degrees Celsius and 35 degrees Celsius. Once cured, the coating is stable in environments up to 60 degrees Celsius. Do not apply GraviShield-500 to surfaces exceeding this limit, as thermal breakdown may occur, rendering the shielding ineffective.`,
      `Maintenance and Alerts: The GraviShield-500 monitoring console displays a status light. An amber light indicates a minor magnetic flux variance; this is normal and requires no immediate action. A flashing red light indicates a severe shield breach. In the event of a flashing red light, immediately evacuate the chamber and shut down the generator.`
    ];

    // Wrap the strings in LangChain Document objects
    const docs = rawDocumentation.map((text, index) => 
      new Document({ 
        pageContent: text, 
        metadata: { source: "gravishield-manual.txt", paragraph: index + 1 } 
      })
    );
    console.log(`✅ Loaded ${docs.length} documentation paragraphs.\n`);

    // 2. Split the documents into smaller semantic chunks
    // Splitting ensures the retriever only pulls relevant information rather than sending massive docs to the LLM.
    console.log("✂️  Splitting documents into smaller chunks...");
    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: 150,
      chunkOverlap: 20
    });
    const splitDocs = await splitter.splitDocuments(docs);
    console.log(`✅ Split documents into ${splitDocs.length} chunks (example chunk size: ~150 characters).\n`);

    // 3. Generate embeddings and load into an In-Memory Vector Store
    console.log("🧠 Generating embeddings and loading into MemoryVectorStore...");
    const embeddings = getEmbeddingsModel();
    const vectorStore = await MemoryVectorStore.fromDocuments(splitDocs, embeddings);
    console.log("✅ Vector database populated successfully.\n");

    // 4. Create a Retriever from our Vector Store
    // A retriever is a standard LangChain Runnable interface that fetches similar documents.
    // Here we configure it to retrieve the top 2 most similar chunks.
    const retriever = vectorStore.asRetriever({ k: 2 });

    // 5. Construct the Prompt Template for RAG
    // RAG prompt templates explicitly instruct the LLM to use only the provided context.
    console.log("📝 Building RAG Prompt Template...");
    const prompt = ChatPromptTemplate.fromTemplate(`You are an Antigravity Corp Support Expert. Answer the question based ONLY on the following context. If you do not know the answer based on the context, say "I cannot find the answer in the provided documentation."

Context:
{context}

Question: {question}

Helpful Answer:`);

    // 6. Define the RAG LCEL Chain
    // We compose the chain:
    // a. Prepare inputs: Context is fetched by passing the user question to the retriever and formatting the docs.
    //    The question itself is passed through unchanged.
    // b. Format the prompt with context and question.
    // c. Invoke the LLM chat model.
    // d. Parse response to string.
    console.log("🔗 Composing the RAG LCEL Chain...");
    const model = getChatModel(0.1); // Low temperature for factual answering
    
    // Helper function to format the list of documents into a single text block
    const formatDocs = (docs: Document[]): string => {
      return docs.map(doc => `- [Source: ${doc.metadata.source}] ${doc.pageContent}`).join("\n\n");
    };

    const ragChain = RunnableSequence.from([
      {
        context: retriever.pipe(formatDocs),
        question: new RunnablePassthrough()
      },
      prompt,
      model,
      new StringOutputParser()
    ]);
    console.log("✅ RAG Chain created.\n");

    // 7. Test the RAG system with various questions
    console.log("💬 --- Running QA Queries ---");
    
    // Query 1: Fact finding
    const question1 = "What is the curing time required between paint layers?";
    console.log(`Question 1: "${question1}"`);
    console.log("🤖 Retrieving context and generating answer...");
    const answer1 = await ragChain.invoke(question1);
    console.log(`Answer 1:\n${answer1}\n`);

    // Query 2: Safety instructions
    const question2 = "What should I do if the monitor console status light is flashing red?";
    console.log(`Question 2: "${question2}"`);
    console.log("🤖 Retrieving context and generating answer...");
    const answer2 = await ragChain.invoke(question2);
    console.log(`Answer 2:\n${answer2}\n`);

    // Query 3: Out-of-bounds safety check (applying knowledge constraint)
    const question3 = "Can I paint GraviShield-500 on my steam exhaust pipe which operates at 85 degrees Celsius?";
    console.log(`Question 3: "${question3}"`);
    console.log("🤖 Retrieving context and generating answer...");
    const answer3 = await ragChain.invoke(question3);
    console.log(`Answer 3:\n${answer3}\n`);

    // Query 4: Query about something outside the context (testing hallucinations block)
    const question4 = "What is the price of GraviShield-500 paint?";
    console.log(`Question 4: "${question4}"`);
    console.log("🤖 Retrieving context and generating answer...");
    const answer4 = await ragChain.invoke(question4);
    console.log(`Answer 4:\n${answer4}\n`);

    console.log("✅ RAG demo completed successfully!");

  } catch (error: any) {
    console.error("❌ Error running Demo 3:", error.message);
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  runRagDemo();
}
