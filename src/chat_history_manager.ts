import { initializeChatModel, displayLangSmithTelemetry } from "./env_config.js";
import { ChatPromptTemplate, MessagesPlaceholder } from "@langchain/core/prompts";
import { RunnableWithMessageHistory } from "@langchain/core/runnables";
import { InMemoryChatMessageHistory } from "@langchain/core/chat_history";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { fileURLToPath } from "url";

/**
 * Chat History Manager Demo: Memory Retention and Session-Isolated Contexts
 */
export async function runHistoryManagerDemo() {
  console.log("\n=======================================================");
  console.log("🧠 SESSION MEMORY DEMO: Chat History & Isolation");
  console.log("=======================================================\n");

  displayLangSmithTelemetry();

  try {
    const model = initializeChatModel(0.4); // Cooler temperature for precise recollection

    console.log("📝 Building Prompt Template with conversational history placeholder...");
    const prompt = ChatPromptTemplate.fromMessages([
      [
        "system",
        "You are a specialized laboratory research assistant. Keep answers brief and professional (max 2 sentences)."
      ],
      new MessagesPlaceholder("history"),
      ["human", "{input}"]
    ]);

    const chain = prompt.pipe(model).pipe(new StringOutputParser());

    console.log("💾 Initializing memory store dictionary...");
    const laboratoryHistoryRegistry: Record<string, InMemoryChatMessageHistory> = {};

    const getLabSessionHistory = (sessionId: string): InMemoryChatMessageHistory => {
      if (!laboratoryHistoryRegistry[sessionId]) {
        laboratoryHistoryRegistry[sessionId] = new InMemoryChatMessageHistory();
      }
      return laboratoryHistoryRegistry[sessionId];
    };

    console.log("🔗 Wrapping processing chain with RunnableWithMessageHistory...");
    const dynamicMemoryChain = new RunnableWithMessageHistory({
      runnable: chain,
      getMessageHistory: getLabSessionHistory,
      inputMessagesKey: "input",
      historyMessagesKey: "history",
    });

    console.log("✅ Chat history manager pipeline compiled successfully.\n");

    // Dr. Harrison's session (ID: 'harrison-lab-session')
    const harrisonSession = { configurable: { sessionId: "harrison-lab-session" } };

    console.log("💬 --- Session Started: Dr. Harrison (ID: 'harrison-lab-session') ---");
    console.log("Researcher: Greetings, this is Dr. Harrison. I'm focusing on graphene thermal conductivity thresholds today.");
    let resp1 = await dynamicMemoryChain.invoke(
      { input: "Greetings, this is Dr. Harrison. I'm focusing on graphene thermal conductivity thresholds today." },
      harrisonSession
    );
    console.log(`Assistant:  ${resp1}\n`);

    console.log("Researcher: Can you confirm what material I am focusing on?");
    let resp2 = await dynamicMemoryChain.invoke(
      { input: "Can you confirm what material I am focusing on?" },
      harrisonSession
    );
    console.log(`Assistant:  ${resp2}\n`);

    // Dr. Kovac's session (ID: 'kovac-lab-session')
    const kovacSession = { configurable: { sessionId: "kovac-lab-session" } };

    console.log("💬 --- Session Started: Dr. Kovac (ID: 'kovac-lab-session') ---");
    console.log("Researcher: Hello. This is Dr. Kovac. My primary research is on YBCO superconducting alloys.");
    let kovacResp1 = await dynamicMemoryChain.invoke(
      { input: "Hello. This is Dr. Kovac. My primary research is on YBCO superconducting alloys." },
      kovacSession
    );
    console.log(`Assistant:  ${kovacResp1}\n`);

    console.log("Researcher: What is my name? Do you recall if I'm studying graphene?");
    let kovacResp2 = await dynamicMemoryChain.invoke(
      { input: "What is my name? Do you recall if I'm studying graphene?" },
      kovacSession
    );
    console.log(`Assistant:  ${kovacResp2}\n`);

    // Resuming Dr. Harrison's session
    console.log("💬 --- Resuming Session: Dr. Harrison ---");
    console.log("Researcher: Can you summarize the core focus of my session?");
    let resp3 = await dynamicMemoryChain.invoke(
      { input: "Can you summarize the core focus of my session?" },
      harrisonSession
    );
    console.log(`Assistant:  ${resp3}\n`);

    console.log("✅ Chat history manager verification completed!");

  } catch (error: any) {
    console.error("❌ Execution Error in Memory Demo:", error.message);
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  runHistoryManagerDemo();
}
