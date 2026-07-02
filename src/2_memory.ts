import { getChatModel, logLangSmithStatus } from "./config.js";
import { ChatPromptTemplate, MessagesPlaceholder } from "@langchain/core/prompts";
import { RunnableWithMessageHistory } from "@langchain/core/runnables";
import { InMemoryChatMessageHistory } from "@langchain/core/chat_history";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { fileURLToPath } from "url";

/**
 * Demo 2: Memory Handling in LangChain
 * 
 * What this demonstrates:
 * 1. Stateful LLMs: LLMs are inherently stateless. Each request is a fresh invocation.
 * 2. RunnableWithMessageHistory: The modern LangChain pattern to wrap chains and manage memory transparently.
 * 3. Session IDs: Isolating conversations for different users/sessions using a dictionary store.
 * 4. Context Retention: Verifying that the LLM remembers previous turns in the conversation.
 */
export async function runMemoryDemo() {
  console.log("\n=======================================================");
  console.log("🧠 DEMO 2: Conversation Memory & Chat History");
  console.log("=======================================================\n");

  logLangSmithStatus();

  try {
    // 1. Initialize the chat model
    const model = getChatModel(0.5); // Slightly lower temperature for more consistent recall

    // 2. Define a Prompt Template with a MessagesPlaceholder for the chat history.
    // The placeholder name "history" matches the historyMessagesKey parameter below.
    console.log("📝 Creating Chat Prompt Template with history placeholder...");
    const prompt = ChatPromptTemplate.fromMessages([
      [
        "system",
        "You are a helpful personal assistant. Keep your responses short and friendly (max 2 sentences)."
      ],
      new MessagesPlaceholder("history"), // This is where previous conversation messages will be injected
      ["human", "{input}"]
    ]);

    // 3. Create the inner chain
    const chain = prompt.pipe(model).pipe(new StringOutputParser());

    // 4. Set up an in-memory session history database.
    // In production, this can be swapped with Redis, DynamoDB, Postgres, etc.
    console.log("💾 Setting up in-memory session history store...");
    const sessionHistoryStore: Record<string, InMemoryChatMessageHistory> = {};

    const getSessionHistory = (sessionId: string): InMemoryChatMessageHistory => {
      if (!sessionHistoryStore[sessionId]) {
        sessionHistoryStore[sessionId] = new InMemoryChatMessageHistory();
      }
      return sessionHistoryStore[sessionId];
    };

    // 5. Wrap the chain in RunnableWithMessageHistory.
    // This wrapper automatically intercepts the call, fetches the history based on sessionId,
    // injects it into the prompt under historyMessagesKey, runs the model,
    // and saves both user input and AI output back into the history store.
    console.log("🔗 Wrapping the chain in RunnableWithMessageHistory...");
    const chainWithMemory = new RunnableWithMessageHistory({
      runnable: chain,
      getMessageHistory: getSessionHistory,
      inputMessagesKey: "input",
      historyMessagesKey: "history",
    });

    console.log("✅ Memory chain composed successfully.\n");

    // 6. Simulate a chat session for User A (Session ID: "alice-session")
    const aliceSession = { configurable: { sessionId: "alice-session" } };

    console.log("💬 --- Conversing with Alice (Session ID: 'alice-session') ---");
    
    console.log("User: Hi! My name is Alice, and my favorite programming language is TypeScript.");
    let response1 = await chainWithMemory.invoke(
      { input: "Hi! My name is Alice, and my favorite programming language is TypeScript." },
      aliceSession
    );
    console.log(`AI:   ${response1}\n`);

    console.log("User: What is my favorite programming language?");
    let response2 = await chainWithMemory.invoke(
      { input: "What is my favorite programming language?" },
      aliceSession
    );
    console.log(`AI:   ${response2}\n`);

    // 7. Simulate a separate chat session for User B (Session ID: "bob-session")
    // This demonstrates session isolation: the LLM shouldn't mix up Alice's name with Bob's.
    const bobSession = { configurable: { sessionId: "bob-session" } };
    
    console.log("💬 --- Conversing with Bob (Session ID: 'bob-session') ---");
    
    console.log("User: Hello! My name is Bob.");
    let responseBob1 = await chainWithMemory.invoke(
      { input: "Hello! My name is Bob." },
      bobSession
    );
    console.log(`AI:   ${responseBob1}\n`);

    console.log("User: What is my name? Do you know who Alice is?");
    let responseBob2 = await chainWithMemory.invoke(
      { input: "What is my name? Do you know who Alice is?" },
      bobSession
    );
    console.log(`AI:   ${responseBob2}\n`);

    // 8. Confirm Alice's session still remembers her details
    console.log("💬 --- Resuming session with Alice ---");
    console.log("User: Can you remind me what we were talking about?");
    let response3 = await chainWithMemory.invoke(
      { input: "Can you remind me what we were talking about?" },
      aliceSession
    );
    console.log(`AI:   ${response3}\n`);

    console.log("✅ Memory demo completed successfully!");

  } catch (error: any) {
    console.error("❌ Error running Demo 2:", error.message);
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  runMemoryDemo();
}
