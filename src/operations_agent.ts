import { initializeChatModel, displayLangSmithTelemetry } from "./env_config.js";
import { tool } from "@langchain/core/tools";
import { z } from "zod";
import { createToolCallingAgent, AgentExecutor } from "langchain/agents";
import { ChatPromptTemplate, MessagesPlaceholder } from "@langchain/core/prompts";
import { fileURLToPath } from "url";

// Tool 1: Coolant Calculator
const calculateCoolantRequirements = tool(
  async ({ areaInSqMeters }) => {
    // ThermoFlux-800 covers 4 square meters of surface per container per phase.
    // It requires a 3-phase application sequence.
    const phases = 3;
    const coveragePerContainer = 4;
    const totalContainers = Math.ceil((areaInSqMeters * phases) / coveragePerContainer);
    
    return `Coolant Assessment Finished:
- Reactor Core Surface Area: ${areaInSqMeters} m²
- Application Phases: ${phases} (Primer, Coolant, Sealant)
- Coverage Factor: ${coveragePerContainer} m² per container per phase
- Order Requirement: ${totalContainers} containers of ThermoFlux-800.`;
  },
  {
    name: "calculateCoolantRequirements",
    description: "Calculates the total number of ThermoFlux-800 coolant containers required for a given reactor core surface area in square meters. Requires areaInSqMeters input.",
    schema: z.object({
      areaInSqMeters: z.number().describe("The total reactor core chamber surface area in square meters"),
    }),
  }
);

// Tool 2: Core Telemetry Checker
const getCoreTelemetry = tool(
  async ({ coreId }) => {
    const registry: Record<string, { status: string; temperature: number; alertLight: string; details: string }> = {
      "core-101": { status: "Online", temperature: 220, alertLight: "Green", details: "Stable operation" },
      "core-202": { status: "Warning", temperature: 480, alertLight: "Amber", details: "Minor Thermal Drift" },
      "core-303": { status: "Critical", temperature: 850, alertLight: "Flashing Red", details: "Containment Seal Failure" },
    };

    const id = coreId.toLowerCase();
    const coreMetrics = registry[id];

    if (!coreMetrics) {
      return `Core ID "${coreId}" was not found in the telemetry records. Active identifiers are: core-101, core-202, core-303.`;
    }

    return `Reactor Core Telemetry [${coreId.toUpperCase()}]:
- Safety Status: ${coreMetrics.status}
- Core Temperature: ${coreMetrics.temperature}°C
- Beacon Alert Light: ${coreMetrics.alertLight}
- Diagnostics: ${coreMetrics.details}`;
  },
  {
    name: "getCoreTelemetry",
    description: "Retrieves current operational metrics and alert status updates for reactor cores. Must provide coreId.",
    schema: z.object({
      coreId: z.string().describe("The ID of the reactor core (e.g. core-101, core-202, core-303)"),
    }),
  }
);

// Tool 3: Emergency Core Shutdown
const triggerCoreShutdown = tool(
  async ({ coreId }) => {
    return `⚠️ FUSION CORE SHUTDOWN SEQUENCE INITIATED for ${coreId.toUpperCase()}!
- Emergency coolant venting active.
- Laser ignition systems cut off.
- Local sector evacuation sirens triggered.
- Safety Status: OPERATIONS INITIATED SUCCESSFULLY.`;
  },
  {
    name: "triggerCoreShutdown",
    description: "Initiates emergency cooldown and reactor core shutdown sequences. Call this tool ONLY if the core status is Critical or the alert light is Flashing Red.",
    schema: z.object({
      coreId: z.string().describe("The ID of the reactor core undergoing shutdown (e.g. core-303)"),
    }),
  }
);

export async function runOperationsAgentDemo() {
  console.log("\n=======================================================");
  console.log("🤖 OPERATIONS AGENT DEMO: Tools & Self-Correction");
  console.log("=======================================================\n");

  displayLangSmithTelemetry();

  try {
    console.log("🛠️  Initializing the LLM with tool bindings...");
    const model = initializeChatModel(0.0); // Zero temperature for logical consistency

    const tools = [calculateCoolantRequirements, getCoreTelemetry, triggerCoreShutdown];

    console.log("📝 Constructing Operations Agent Prompt Template...");
    const prompt = ChatPromptTemplate.fromMessages([
      [
        "system",
        "You are the Aether Fusion Systems AI Safety and Control Operations Concierge.\n" +
        "You assist control room engineers by checking metrics, calculating coolant requirements, and running core diagnostics.\n" +
        "Always inspect live telemetry before executing core safety actions. If telemetry reveals a Critical status or a 'Flashing Red' light, you MUST trigger the emergency core shutdown tool immediately."
      ],
      new MessagesPlaceholder("chat_history"),
      ["human", "{input}"],
      new MessagesPlaceholder("agent_scratchpad"),
    ]);

    console.log("🧠 Creating the tool-calling agent pipeline...");
    const operationsAgent = createToolCallingAgent({
      llm: model,
      tools,
      prompt,
    });

    console.log("⚙️  Configuring AgentExecutor driver loop...");
    const agentExecutor = new AgentExecutor({
      agent: operationsAgent,
      tools,
      verbose: true,
    });
    console.log("✅ Agent infrastructure compiled.\n");

    // Scenario A: Product Calculation
    console.log("\n💬 --- SCENARIO A: Coolant Volume Calculation ---");
    const queryA = "We need to seal a new fusion containment vault with 60 square meters of core surface. How many containers of ThermoFlux-800 must we order?";
    console.log(`Query: "${queryA}"`);
    console.log("🤖 Running agent execution flow...");
    const resA = await agentExecutor.invoke({
      input: queryA,
      chat_history: []
    });
    console.log(`\nAgent Answer:\n${resA.output}\n`);

    // Scenario B: Core Status Check
    console.log("\n💬 --- SCENARIO B: Core Telemetry Diagnostics ---");
    const queryB = "Can you retrieve the telemetry stats for core-202?";
    console.log(`Query: "${queryB}"`);
    console.log("🤖 Running agent execution flow...");
    const resB = await agentExecutor.invoke({
      input: queryB,
      chat_history: []
    });
    console.log(`\nAgent Answer:\n${resB.output}\n`);

    // Scenario C: Multi-Step Containment Check and Emergency Action
    console.log("\n💬 --- SCENARIO C: Emergency Anomaly Safety Procedure ---");
    const queryC = "We are observing anomalous heat signatures from core-303. Check its current telemetry and perform any required safety actions immediately.";
    console.log(`Query: "${queryC}"`);
    console.log("🤖 Running agent execution flow...");
    const resC = await agentExecutor.invoke({
      input: queryC,
      chat_history: []
    });
    console.log(`\nAgent Answer:\n${resC.output}\n`);

    console.log("✅ Operations agent verification finished!");

  } catch (error: any) {
    console.error("❌ Execution Error in Operations Agent:", error.message);
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  runOperationsAgentDemo();
}
