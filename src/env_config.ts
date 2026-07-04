import * as dotenv from "dotenv";
import { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";
import { ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { Embeddings } from "@langchain/core/embeddings";

// Auto-load config variables from local environment file
dotenv.config({ override: true });

export type ServiceProvider = "google" | "openai";

/**
 * Resolves the configuration parameter for the active model provider.
 */
export function getActiveProvider(): ServiceProvider {
  const provider = (process.env.MODEL_PROVIDER || "google").toLowerCase();
  
  if (provider !== "google" && provider !== "openai") {
    throw new Error(
      `Unsupported configuration provider "${provider}". Choose either "google" or "openai".`
    );
  }
  
  return provider as ServiceProvider;
}

/**
 * Instantiates the appropriate LLM chat engine based on the active environment configuration.
 */
export function initializeChatModel(tempValue = 0.7): BaseChatModel {
  const selectedProvider = getActiveProvider();

  if (selectedProvider === "google") {
    const key = process.env.GOOGLE_API_KEY;
    if (!key || key === "your_google_api_key_here") {
      throw new Error(
        "Critical error: GOOGLE_API_KEY is not defined in the environment.\n" +
        "Get one at Google AI Studio: https://aistudio.google.com/"
      );
    }
    return new ChatGoogleGenerativeAI({
      apiKey: key,
      model: "gemini-1.5-flash",
      temperature: tempValue,
      maxOutputTokens: 2048,
    });
  } else {
    const key = process.env.OPENAI_API_KEY;
    if (!key || key === "your_openai_api_key_here") {
      throw new Error(
        "Critical error: OPENAI_API_KEY is not defined in the environment.\n" +
        "Get one at OpenAI: https://platform.openai.com/"
      );
    }
    return new ChatOpenAI({
      apiKey: key,
      model: "gpt-4o-mini",
      temperature: tempValue,
    });
  }
}

/**
 * Instantiates the appropriate vector embedding engine based on the active environment configuration.
 */
export function initializeEmbeddings(): Embeddings {
  const selectedProvider = getActiveProvider();

  if (selectedProvider === "google") {
    const key = process.env.GOOGLE_API_KEY;
    if (!key || key === "your_google_api_key_here") {
      throw new Error("Critical error: GOOGLE_API_KEY is missing for embeddings generation.");
    }
    return new GoogleGenerativeAIEmbeddings({
      apiKey: key,
      model: "text-embedding-004",
    });
  } else {
    const key = process.env.OPENAI_API_KEY;
    if (!key || key === "your_openai_api_key_here") {
      throw new Error("Critical error: OPENAI_API_KEY is missing for embeddings generation.");
    }
    return new OpenAIEmbeddings({
      apiKey: key,
      model: "text-embedding-3-small",
    });
  }
}

/**
 * Displays tracing telemetry details for educational verification.
 */
export function displayLangSmithTelemetry(): void {
  const isTracingOn = process.env.LANGCHAIN_TRACING_V2 === "true";
  const prjName = process.env.LANGCHAIN_PROJECT || "default";
  
  console.log("\x1b[36m%s\x1b[0m", "\n💡 [Trace Status Report] 💡");
  if (isTracingOn) {
    console.log(`✅ Telemetry: LangSmith tracing is ENABLED.`);
    console.log(`📂 Log Namespace: "${prjName}"`);
    console.log(`🔗 Target Endpoint: ${process.env.LANGCHAIN_ENDPOINT || "https://api.smith.langchain.com"}`);
  } else {
    console.log(`⚠️ Telemetry: LangSmith tracing is DISABLED.`);
    console.log(`💡 Note: To capture tracing metrics, define LANGCHAIN_TRACING_V2=true in the .env configuration.`);
  }
  console.log("---------------------------\n");
}
