import * as dotenv from "dotenv";
import { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";
import { ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { Embeddings } from "@langchain/core/embeddings";

// Load environment variables from .env file, forcing override of existing shell environment variables
dotenv.config({ override: true });

export type ModelProvider = "google" | "openai";

/**
 * Validates environment variables and retrieves the active model provider.
 */
export function getProvider(): ModelProvider {
  const provider = (process.env.MODEL_PROVIDER || "google").toLowerCase();
  
  if (provider !== "google" && provider !== "openai") {
    throw new Error(
      `Invalid MODEL_PROVIDER "${provider}" in environment variables. Must be "google" or "openai".`
    );
  }
  
  return provider as ModelProvider;
}

/**
 * Creates and returns the LLM (Chat Model) instance based on the configuration.
 * Configures temperature and other parameters, throwing clear guidance if keys are missing.
 */
export function getChatModel(temperature = 0.7): BaseChatModel {
  const provider = getProvider();

  if (provider === "google") {
    const apiKey = process.env.GOOGLE_API_KEY;
    if (!apiKey || apiKey === "your_google_api_key_here") {
      throw new Error(
        "Missing GOOGLE_API_KEY in environment. Please set it in your .env file.\n" +
        "You can get a free key from Google AI Studio: https://aistudio.google.com/"
      );
    }
    // Initialize Google Gemini Chat Model (using gemini-1.5-flash as default cost-efficient/fast model)
    return new ChatGoogleGenerativeAI({
      apiKey,
      model: "gemini-1.5-flash",
      temperature,
      maxOutputTokens: 2048,
    });
  } else {
    const apiKey = process.env.OPENAI_API_KEY;
    if (!apiKey || apiKey === "your_openai_api_key_here") {
      throw new Error(
        "Missing OPENAI_API_KEY in environment. Please set it in your .env file.\n" +
        "You can get a key from OpenAI: https://platform.openai.com/"
      );
    }
    // Initialize OpenAI Chat Model (using gpt-4o-mini as default cost-efficient/fast model)
    return new ChatOpenAI({
      apiKey,
      model: "gpt-4o-mini",
      temperature,
    });
  }
}

/**
 * Creates and returns the Embeddings model instance based on the configuration.
 */
export function getEmbeddingsModel(): Embeddings {
  const provider = getProvider();

  if (provider === "google") {
    const apiKey = process.env.GOOGLE_API_KEY;
    if (!apiKey || apiKey === "your_google_api_key_here") {
      throw new Error("Missing GOOGLE_API_KEY for embedding generation. Please set it in your .env file.");
    }
    return new GoogleGenerativeAIEmbeddings({
      apiKey,
      model: "text-embedding-004", // Standard Google embedding model
    });
  } else {
    const apiKey = process.env.OPENAI_API_KEY;
    if (!apiKey || apiKey === "your_openai_api_key_here") {
      throw new Error("Missing OPENAI_API_KEY for embedding generation. Please set it in your .env file.");
    }
    return new OpenAIEmbeddings({
      apiKey,
      model: "text-embedding-3-small", // Cost-effective OpenAI embedding model
    });
  }
}

/**
 * Prints LangSmith tracing status for educational logging.
 */
export function logLangSmithStatus(): void {
  const tracing = process.env.LANGCHAIN_TRACING_V2 === "true";
  const project = process.env.LANGCHAIN_PROJECT || "default";
  
  console.log("\x1b[36m%s\x1b[0m", "\n--- LangSmith Tracing Status ---");
  if (tracing) {
    console.log(`✅ LangSmith Tracing is ENABLED.`);
    console.log(`📂 Project Name: "${project}"`);
    console.log(`🔗 Traces will be uploaded to: ${process.env.LANGCHAIN_ENDPOINT || "https://api.smith.langchain.com"}`);
  } else {
    console.log(`⚠️ LangSmith Tracing is DISABLED.`);
    console.log(`💡 To enable execution tracing, add LANGCHAIN_TRACING_V2=true and your LANGCHAIN_API_KEY to your .env file.`);
  }
  console.log("--------------------------------\n");
}
