# 🚀 LangChain Core Playbook & Tracing Guide

Welcome to the **LangChain Core Playbook** repository! This project serves as an interactive playground demonstrating core LLM engineering patterns in TypeScript using **LangChain (v0.3)** and monitoring them with **LangSmith**.

This refactored playground demonstrates how to structure prompt/memory/retrieval systems, build autonomous tool-calling agents, and use LangSmith traces to inspect and debug complex LLM reasoning flows.

---

## 📚 Table of Contents
1. [Core Abstractions & LangChain Benefits](#-core-abstractions--langchain-benefits)
2. [Structuring TypeScript LLM Applications](#-structuring-typescript-llm-applications)
3. [Playbook Overview & Walkthrough](#-playbook-overview--walkthrough)
4. [Setting Up and Running Demos](#-setting-up-and-running-demos)
5. [Telemetry & Debugging with LangSmith](#-telemetry--debugging-with-langsmith)

---

## 💡 Core Abstractions & LangChain Benefits

In its simplest form, building an LLM app seems like a matter of making an API request. However, as applications scale and incorporate external data (RAG) and dynamic actions (agents), developers face several systemic challenges:

* **LLM Provider Agnosticism:** LLM providers (Google Gemini, OpenAI, Anthropic) have different API signatures. LangChain provides a unified abstraction (`BaseChatModel`) allowing you to swap models in one line of code without rewriting your application logic.
* **Composability (LCEL):** LangChain Expression Language (LCEL) allows you to declare execution chains using the pipe operator (`.pipe()`). This automatically supports synchronous, asynchronous, streaming, and batch execution out of the box.
* **Statelessness of Models:** LLMs have no memory. LangChain abstracts chat history management through unified interfaces like `RunnableWithMessageHistory` and automatic storage connectors.
* **Retrieval-Augmented Generation (RAG):** Providing private data (manuals, docs) to an LLM requires loading, splitting, embedding, and semantic indexing. LangChain standardizes these steps with Document loaders, Text splitters, Embedding models, and Vector stores.
* **Agentic Execution:** Standard LLM code runs linearly. An **Agent** uses the LLM as a "reasoning engine" to interact with tools (e.g. databases, calculators, external APIs) in an autonomous loop until the user request is resolved.

---

## 🛠️ Structuring TypeScript LLM Applications

A modern LangChain application in TypeScript requires proper configuration to utilize **ES Modules (ESM)**, async/await streams, and path resolutions.

### Key Configuration Elements:
1. **`tsconfig.json`**:
   * `"target": "ES2022"`: Ensures compile-level compatibility with modern JavaScript features.
   * `"module": "NodeNext"` & `"moduleResolution": "NodeNext"`: Enables native Node.js ESM import conventions (such as appending `.js` extensions to local typescript imports).
2. **`package.json`**:
   * Standardizes dev scripts to execute typescript files directly without manual compiling by using `tsx`.
3. **Environment Setup**:
   * Uses `dotenv` to safely load API keys (`GOOGLE_API_KEY`, `OPENAI_API_KEY`, etc.) and LangSmith trace options, preventing secrets from leaking into the repository.

---

## 📂 Playbook Overview & Walkthrough

The project is divided into four sequential modules inside `src/`. Each demo demonstrates a core LangChain capability.

### 📁 Codebase Directory Layout
```
├── src/
│   ├── env_config.ts             # Central configuration, key validation, and LLM selection
│   ├── model_pipeline.ts         # Demo 1: Direct model invocation, prompt templates, and streaming
│   ├── chat_history_manager.ts   # Demo 2: Stateful conversation and isolated session history
│   ├── document_retriever.ts     # Demo 3: Doc splitting, embedding generation, Vector Store, & RAG QA
│   ├── operations_agent.ts       # Demo 4: Tool-calling agent, Zod schemas, and safety-critical execution
│   └── playground_cli.ts         # Interactive CLI wrapper to run all modules
├── package.json                  # Node project configurations & dependencies
├── tsconfig.json                 # TypeScript compiler configurations
├── .env.example                  # Template for required environment variables
└── README.md                     # This instructions playbook
```

---

### 🧩 Module Walkthrough

#### 1️⃣ Model Setup & Prompt Flow (`src/model_pipeline.ts`)
Demonstrates how prompt templates parse static instructions and inject variables.
```typescript
const prompt = ChatPromptTemplate.fromMessages([
  ["system", "You are an expert Technology Concept Synthesizer. Explain the concept in a structured, professional, and clear manner."],
  ["human", "Deconstruct the core architectural elements of the software concept '{concept}'."]
]);
const chain = prompt.pipe(model).pipe(new StringOutputParser());
```
* **Why it matters:** The pipe sequence creates a declarative, type-safe execution graph that can easily support **streaming outputs** chunk-by-chunk for low-latency interfaces.

#### 2️⃣ Stateful Memory & Chat History (`src/chat_history_manager.ts`)
Since LLM APIs are stateless, we wrap the LCEL chain in `RunnableWithMessageHistory` to manage state automatically.
```typescript
const dynamicMemoryChain = new RunnableWithMessageHistory({
  runnable: chain,
  getMessageHistory: (sessionId) => getLabSessionHistory(sessionId),
  inputMessagesKey: "input",
  historyMessagesKey: "history",
});
```
* **Why it matters:** It keeps track of previous inputs and outputs, injecting them into the `MessagesPlaceholder("history")` slot. It ensures session isolation (e.g. Dr. Harrison's material science context does not leak into Dr. Kovac's superconductivity context).

#### 3️⃣ Context Management & RAG (`src/document_retriever.ts`)
Demonstrates context loading, document splitting with `RecursiveCharacterTextSplitter`, generating vector embeddings using Google/OpenAI embedding APIs, and performing semantic search queries using `MemoryVectorStore`.
* **Domain Theme:** Operations manual for **ThermoFlux-800 thermal coolant sealant** developed by **Aether Fusion Systems**.
* **Why it matters:** RAG allows LLMs to query proprietary databases or manuals. It sets a context window where the model is constrained to answer *only* based on the retrieved documents, preventing hallucinations.

#### 4️⃣ Tool-Calling Agent (`src/operations_agent.ts`)
Creates a reactive, autonomous agent using LangChain's standard `createToolCallingAgent` and runs it using `AgentExecutor`.
* **Available Tools:**
  1. `calculateCoolantRequirements`: Uses Zod to parse `areaInSqMeters` and calculates sealant container volume.
  2. `getCoreTelemetry`: Fetches real-time reactor core status updates (e.g., core temperature, safety beacon alert light).
  3. `triggerCoreShutdown`: Initiates emergency cooldown sequence if telemetry indicates a containment seal failure.
* **Why it matters:** It showcases **multi-step reasoning**. When the user asks: *"We are observing anomalous heat signatures from core-303. Check its current telemetry and perform any required safety actions immediately,"* the agent calls `getCoreTelemetry` first. Seeing status `Critical` and beacon alert light `Flashing Red`, it determines that it must trigger the `triggerCoreShutdown` tool, completes the shutdown activation, and outputs the final response.

---

## ⚡ Setting Up and Running Demos

### Prerequisites
* [Node.js](https://nodejs.org/) (v18 or higher recommended)
* A Google Gemini API key (from [Google AI Studio](https://aistudio.google.com/)) OR an OpenAI API key (from [OpenAI Platform](https://platform.openai.com/)).

### Step 1: Clone and Install
In your terminal, navigate to this project folder and run:
```bash
npm install
```

### Step 2: Configure Environment Variables
1. Copy the template `.env.example` file to create a `.env` file:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and fill in your details:
   ```env
   # Choose your provider: 'google' (Gemini) or 'openai' (ChatGPT)
   MODEL_PROVIDER=google
   
   # Add your model API key
   GOOGLE_API_KEY=AIzaSy...
   
   # (Highly Recommended) Add your LangSmith credentials
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
   LANGCHAIN_API_KEY=lsv2_pt_...
   LANGCHAIN_PROJECT=langchain-core-playbook
   ```

### Step 3: Run the Demos!
You can run any demo directly using the npm scripts:
* **Interactive CLI Menu:**
  ```bash
  npm start
  ```
* **Run Individual Demos directly:**
  ```bash
  npm run demo:pipeline    # Runs Model Pipeline & LCEL Streaming
  npm run demo:history     # Runs Session-Isolated History Manager
  npm run demo:retriever   # Runs Doc Retrieval & RAG
  npm run demo:agent       # Runs Autonomous Operations Agent
  ```

---

## 🔍 Telemetry & Debugging with LangSmith

When you run complex chains or multi-step agents, it can be extremely difficult to see what is happening "under the hood." 

*Why did the agent fail? What arguments did it pass to the tool? What prompt was actually sent to the LLM?*

This is where **LangSmith** becomes invaluable. By setting `LANGCHAIN_TRACING_V2=true` in your `.env` file, every run of your LangChain components is automatically recorded in your LangSmith dashboard.

### 🌟 Key Ways LangSmith Helps You Debug:

#### 1. Visualizing the Execution Tree (Trace Graph)
In the LangSmith dashboard, complex pipelines are laid out as nested trees. For instance, in our **RAG Demo (Demo 3)**, you can see:
* The root `RunnableSequence` invocation.
* The branch child `Retriever` executing a similarity search against the vector store.
* The outputs of the retriever (raw text chunks) formatted into the `ChatPromptTemplate`.
* The final prompt text string passed to the LLM chat model.
* The raw tokens generated by the LLM.

#### 2. Inspecting Agent Tool-Calling Loops
For the **Operations Agent Demo (Demo 4)**, the execution flow is dynamic. LangSmith displays the steps as a loop:
1. **Model Call 1:** Input is parsed, LLM returns a JSON request to call `getCoreTelemetry` with `coreId: "core-303"`.
2. **Tool Execution:** The console shows the local JS function `getCoreTelemetry` executes and returns the status string.
3. **Model Call 2:** The LLM receives the status string, notices it says `Critical` / `Flashing Red`, and returns a JSON request to call `triggerCoreShutdown` with `coreId: "core-303"`.
4. **Tool Execution:** The local core shutdown safety function is fired.
5. **Model Call 3:** The LLM receives the shutdown success message, summarizes it, and presents it to the user.
*In LangSmith, you can click on each individual model call and tool execution to verify the exact inputs, outputs, schemas, and token costs.*

#### 3. Diagnosing Failures & Latency
* **Errors:** If a tool throws a syntax error, or if your database query fails, LangSmith will highlight that node in **Red** and output the full stack trace, making debugging instantaneous.
* **Latency:** You can see exactly which node in your chain took the longest (e.g. did document retrieval take 10ms, while the LLM generation took 1800ms?).
* **Token Costs:** LangSmith calculates the token count (input & output) for every call, allowing you to estimate and optimize API expenses.
