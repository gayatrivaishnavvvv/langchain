# 🚀 LangChain TypeScript Fundamentals & Tracing Guide

Welcome to the **LangChain TypeScript Fundamentals** repository! This project is designed as an educational playground and practical assignment workspace. It demonstrates the essential patterns of building modern, state-of-the-art AI applications in TypeScript using **LangChain (v0.2/v0.3)** and monitoring them with **LangSmith**.

Here, you will learn why LangChain is a staple of AI engineering, how to structure prompt/memory/retrieval systems, how to build tool-calling agents, and how to use LangSmith traces to inspect and debug complex LLM reasoning chains.

---

## 📚 Table of Contents
1. [What is LangChain and Why Use It?](#-what-is-langchain-and-why-use-it)
2. [Structuring LLM Applications in TypeScript](#-structuring-llm-applications-in-typescript)
3. [Project Overview & Walkthrough](#-project-overview--walkthrough)
4. [Setting Up and Running the Code](#-setting-up-and-running-the-code)
5. [Debugging and Inspecting with LangSmith](#-debugging-and-inspecting-with-langsmith)

---

## 💡 What is LangChain and Why Use It?

In its simplest form, building an LLM app seems like a matter of making an API request. However, as applications scale and incorporate external data (RAG) and dynamic actions (agents), developers face several systemic challenges:

### The Problems LangChain Solves
* **LLM Provider Agnosticism:** LLM providers (Google Gemini, OpenAI, Anthropic, Cohere) have different API signatures and structures. LangChain provides a unified abstraction (`BaseChatModel`) allowing you to swap models in one line of code without rewritng your application logic.
* **Composability (LCEL):** LangChain Expression Language (LCEL) allows you to declare execution chains using the pipe operator (`.pipe()`). This automatically supports synchronous, asynchronous, streaming, and batch execution out of the box.
* **Statelessness of Models:** LLMs have no memory. LangChain abstracts chat history management through unified interfaces like `RunnableWithMessageHistory` and automatic storage connectors.
* **Retrieval-Augmented Generation (RAG):** Providing private data (PDFs, docs, APIs) to an LLM requires loading, splitting, embedding, and semantic indexing. LangChain standardizes these steps with Document Loaders, Text Splitters, Embedding models, and Vector Stores.
* **Agentic Execution:** Standard LLM code runs linearly. An **Agent** uses the LLM as a "reasoning engine" to interact with tools (e.g. databases, calculators, external APIs) in an autonomous loop until the user request is resolved.

---

## 🛠️ Structuring LLM Applications in TypeScript

A modern LangChain application in TypeScript requires proper configuration to utilize **ES Modules (ESM)**, async/await streams, and path resolutions.

### Key Configuration Elements:
1. **`tsconfig.json`**:
   * `"target": "ES2022"`: Ensures compile-level compatibility with modern JavaScript features.
   * `"module": "NodeNext"` & `"moduleResolution": "NodeNext"`: Enables native Node.js ESM import conventions (such as appending `.js` extensions to local typescript imports).
2. **`package.json`**:
   * Standardizes dev scripts to execute typescript files directly without manual compiling by using `ts-node`.
3. **Environment Setup**:
   * Uses `dotenv` to safely load API keys (`GOOGLE_API_KEY`, `OPENAI_API_KEY`, etc.) and LangSmith trace options, preventing secrets from leaking into the repository.

---

## 📂 Project Overview & Walkthrough

The project is divided into four sequential modules inside `src/`. Each demo demonstrates a core LangChain capability.

### 📁 Codebase Directory Layout
```
├── src/
│   ├── config.ts         # Central configuration, key validation, and LLM selection
│   ├── 1_model_setup.ts  # Demo 1: Direct model invocation, prompt templates, and streaming
│   ├── 2_memory.ts       # Demo 2: Stateful conversation and isolated session history
│   ├── 3_rag.ts          # Demo 3: Doc splitting, embedding generation, Vector Store, & RAG QA
│   ├── 4_agent.ts        # Demo 4: Tool-calling agent, Zod schemas, and safety-critical execution
│   └── index.ts          # Interactive CLI wrapper to run all modules
├── package.json          # Node project configurations & dependencies
├── tsconfig.json         # TypeScript compiler configurations
├── .env.example          # Template for required environment variables
└── README.md             # This educational instruction manual
```

---

### 🧩 Module Walkthrough

#### 1️⃣ Model Setup & Prompt Flow (`src/1_model_setup.ts`)
Demonstrates how prompt templates parse static instructions and inject variables.
```typescript
const prompt = ChatPromptTemplate.fromMessages([
  ["system", "You are an AI Coding Coach. Explain concepts in a concise manner using emojis."],
  ["human", "Explain what the {concept} is in software engineering."]
]);
const chain = prompt.pipe(model).pipe(new StringOutputParser());
```
* **Why it matters:** The pipe sequence creates a declarative, type-safe execution graph that can easily support **streaming outputs** chunk-by-chunk for low-latency web interfaces.

#### 2️⃣ Stateful Memory & Chat History (`src/2_memory.ts`)
Since LLM APIs are stateless, we wrap the LCEL chain in `RunnableWithMessageHistory` to manage state automatically.
```typescript
const chainWithMemory = new RunnableWithMessageHistory({
  runnable: chain,
  getMessageHistory: (sessionId) => getSessionHistory(sessionId),
  inputMessagesKey: "input",
  historyMessagesKey: "history",
});
```
* **Why it matters:** It keeps track of previous inputs and outputs, injecting them into the `MessagesPlaceholder("history")` slot. It ensures session isolation (e.g. Alice's conversation doesn't leak into Bob's conversation).

#### 3️⃣ Context Management & RAG (`src/3_rag.ts`)
Demonstrates context loading, document splitting with `RecursiveCharacterTextSplitter`, generating vector embeddings using Google/OpenAI embedding APIs, and performing semantic search queries using `MemoryVectorStore`.
* **Why it matters:** RAG allows LLMs to query proprietary databases or manuals. It sets a context window where the model is constrained to answer *only* based on the retrieved documents, preventing hallucinations.

#### 4️⃣ Tool-Calling Agent (`src/4_agent.ts`)
Creates a reactive, autonomous agent using LangChain's standard `createToolCallingAgent` and runs it using `AgentExecutor`.
* **Available Tools:**
  1. `calculateProductUsage`: Uses Zod to parse `areaInSqMeters` and runs math to calculate paint coverage.
  2. `getChamberStatus`: Fetches real-time mocked chamber telemetry (e.g. temperature, alert color light).
  3. `triggerEmergencyEvacuation`: Sound alarms and shuts down generators if telemetry indicates critical conditions.
* **Why it matters:** It showcases **multi-step reasoning**. When the user asks: *"I'm hearing weird vibrations from Chamber-303, check its status and let me know if we need to do anything,"* the agent calls `getChamberStatus` first. Seeing status `Critical` and light `Flashing Red`, it determines that it must trigger the `triggerEmergencyEvacuation` tool, completes the alarm activation, and outputs the final response.

---

## ⚡ Setting Up and Running the Code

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
   LANGCHAIN_PROJECT=langchain-typescript-fundamentals
   ```

### Step 3: Run the Demos!
You can run any demo directly using the npm scripts:
* **Interactive CLI Menu:**
  ```bash
  npm start
  ```
* **Run Individual Demos directly:**
  ```bash
  npm run demo:model     # Runs Model & LCEL Streaming
  npm run demo:memory    # Runs Session-Isolated Memory
  npm run demo:rag       # Runs Doc Retrieval & QA
  npm run demo:agent     # Runs Autonomous Operations Agent
  ```

---

## 🔍 Debugging and Inspecting with LangSmith

When you run complex chains or multi-step agents, it can be extremely difficult to see what is happening "under the hood." 

*Why did the agent fail? What arguments did it pass to the tool? What prompt was actually sent to the LLM?*

This is where **LangSmith** becomes invaluable. By setting `LANGCHAIN_TRACING_V2=true` in your `.env` file, every run of your LangChain components is automatically recorded in your LangSmith dashboard.

### 🌟 4 Key Ways LangSmith Helps You Debug:

#### 1. Visualizing the Execution Tree (Trace Graph)
In the LangSmith dashboard, complex pipelines are laid out as nested trees. For instance, in our **RAG Demo (Demo 3)**, you can see:
* The root `RunnableSequence` invocation.
* The branch child `Retriever` executing a similarity search against the vector store.
* The outputs of the retriever (raw text chunks) formatted into the `ChatPromptTemplate`.
* The final prompt text string passed to the LLM chat model.
* The raw tokens generated by the LLM.

#### 2. Inspecting Agent Tool-Calling Loops
For the **Agent Demo (Demo 4)**, the execution flow is dynamic. LangSmith displays the steps as a loop:
1. **Model Call 1:** Input is parsed, LLM returns a JSON request to call `getChamberStatus` with `chamberId: "chamber-303"`.
2. **Tool Execution:** The console shows the local JS function `getChamberStatus` executes and returns the status string.
3. **Model Call 2:** The LLM receives the status string, notices it says `Critical` / `Flashing Red`, and returns a JSON request to call `triggerEmergencyEvacuation` with `chamberId: "chamber-303"`.
4. **Tool Execution:** The local evacuation alarm script is fired.
5. **Model Call 3:** The LLM receives the evacuation success message, summarizes it, and presents it to the user.
*In LangSmith, you can click on each individual model call and tool execution to verify the exact inputs, outputs, schemas, and token costs.*

#### 3. Diagnosing Failures & Latency
* **Errors:** If a tool throws a syntax error, or if your database query fails, LangSmith will highlight that node in **Red** and output the full stack trace, making debugging instantaneous.
* **Latency:** You can see exactly which node in your chain took the longest (e.g. did document retrieval take 10ms, while the LLM generation took 1800ms?).
* **Token Costs:** LangSmith calculates the token count (input & output) for every call, allowing you to estimate and optimize API expenses.

#### 4. Playground Mode & Prompt Tweak
You can click any LLM call inside a LangSmith trace and hit the **"Playground"** button. This opens the exact prompt in a playground UI where you can modify the text, adjust temperature, and test different LLM models directly, helping you debug model hallucinations or improve prompt formatting without editing a single line of local code.

---

### 🎓 Assignment Submission Checklist
- [x] Clear explanation of LangChain abstractions.
- [x] Correct TS configuration and dependency structures.
- [x] Modular implementation of Models, LCEL, Memory, RAG, and Agents.
- [x] Integration guides and description of LangSmith tracing logs.
