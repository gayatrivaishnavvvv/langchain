import { getChatModel, logLangSmithStatus } from "./config.js";
import { tool } from "@langchain/core/tools";
import { z } from "zod";
import { createToolCallingAgent, AgentExecutor } from "langchain/agents";
import { ChatPromptTemplate, MessagesPlaceholder } from "@langchain/core/prompts";
import { fileURLToPath } from "url";

/**
 * Demo 4: Tool-Calling Agents
 * 
 * What this demonstrates:
 * 1. Custom Tools: Defining executable code blocks with input validation using Zod.
 * 2. Tool-Calling Agents: Giving the LLM access to external tools and letting it decide when and how to call them.
 * 3. AgentExecutor: Running the loop that manages agent execution, tool triggers, and feeding tool outputs back to the model.
 * 4. Multi-Step Reasoning: Showing how the model uses tools to solve questions it couldn't answer alone (e.g. math and real-time state).
 */

// Define Tool 1: Material Calculator
const calculateProductUsage = tool(
  async ({ areaInSqMeters }) => {
    // GraviShield-500 covers 5 square meters per can per layer. 
    // It requires a 3-layer system. So total cans = Math.ceil((area * 3) / 5)
    const layers = 3;
    const coveragePerCan = 5;
    const totalCans = Math.ceil((areaInSqMeters * layers) / coveragePerCan);
    return `Calculation Completed:
- Total Surface Area: ${areaInSqMeters} m²
- Required Layers: ${layers} (Primer, Shielding, Finish)
- Coverage rate: ${coveragePerCan} m² per can per layer
- Total cans required: ${totalCans} cans of GraviShield-500.`;
  },
  {
    name: "calculateProductUsage",
    description: "Calculates the total number of GraviShield-500 paint cans needed for a given surface area in square meters. Must provide areaInSqMeters.",
    schema: z.object({
      areaInSqMeters: z.number().describe("The total surface area of the chamber walls and ceiling in square meters"),
    }),
  }
);

// Define Tool 2: Telemetry Logger
const getSystemStatus = tool(
  async ({ chamberId }) => {
    const statuses: Record<string, { status: string; temperature: number; alertLight: string; flux: string }> = {
      "chamber-101": { status: "Online", temperature: 22, alertLight: "Green", flux: "Normal" },
      "chamber-202": { status: "Warning", temperature: 38, alertLight: "Amber", flux: "Minor Flux Variance" },
      "chamber-303": { status: "Critical", temperature: 72, alertLight: "Flashing Red", flux: "Severe Shield Breach" },
    };
    
    const id = chamberId.toLowerCase();
    const info = statuses[id];
    
    if (!info) {
      return `Chamber "${chamberId}" not found in system telemetry registry. Available IDs are: chamber-101, chamber-202, chamber-303.`;
    }
    
    return `Chamber Telemetry Report [${chamberId.toUpperCase()}]:
- Operational Status: ${info.status}
- Temperature: ${info.temperature}°C
- Indicator Light: ${info.alertLight}
- Magnetic Flux: ${info.flux}`;
  },
  {
    name: "getChamberStatus",
    description: "Fetches live telemetry metrics and system warning statuses for research chambers. Must provide chamberId.",
    schema: z.object({
      chamberId: z.string().describe("The ID of the chamber (e.g. chamber-101, chamber-202, chamber-303)"),
    }),
  }
);

// Define Tool 3: Emergency Escalate Action
const triggerEmergencyEvacuation = tool(
  async ({ chamberId }) => {
    return `⚠️ EMERGENCY ALARM TRIGGERED for ${chamberId.toUpperCase()}!
- Evacuation sirens activated.
- Shielding generator power source shut down automatically.
- Emergency services notified.
- Response Status: ACTION COMPLETED SUCCESSFULLY.`;
  },
  {
    name: "triggerEmergencyEvacuation",
    description: "Sounds evacuation alarms, cuts generator power, and triggers immediate evacuation of the research chamber. Call this tool ONLY if the chamber status is Critical or the alert light is Flashing Red.",
    schema: z.object({
      chamberId: z.string().describe("The ID of the chamber undergoing evacuation (e.g. chamber-303)"),
    }),
  }
);

export async function runAgentDemo() {
  console.log("\n=======================================================");
  console.log("🤖 DEMO 4: Tool-Calling Agent & Executor");
  console.log("=======================================================\n");

  logLangSmithStatus();

  try {
    // 1. Initialize the LLM (requires a model supporting tool/function calling)
    console.log("🛠️  Initializing the LLM with tool-calling capabilities...");
    const llm = getChatModel(0.0); // Keep temperature 0 for tool accuracy
    
    // 2. Define the tool roster
    const tools = [calculateProductUsage, getChamberStatus, triggerEmergencyEvacuation];

    // 3. Define the Prompt Template
    // The prompt must contain a MessagesPlaceholder named "agent_scratchpad"
    // This allows the agent to serialize and record intermediate tool calls and responses.
    console.log("📝 Building Agent Prompt Template...");
    const prompt = ChatPromptTemplate.fromMessages([
      [
        "system",
        "You are the Antigravity Corp AI Safety and Support Operations Concierge.\n" +
        "You assist technicians by analyzing issues, calculating paint amounts, and monitoring telemetry.\n" +
        "Always check live telemetry before making safety decisions. If telemetry reveals a Critical status or a 'Flashing Red' light, you MUST trigger the emergency evacuation tool immediately."
      ],
      new MessagesPlaceholder("chat_history"),
      ["human", "{input}"],
      new MessagesPlaceholder("agent_scratchpad"), // Required for agent's inner-loop reasoning
    ]);

    // 4. Create the Tool-Calling Agent
    // This binds the tools to the LLM and formats them for API submission.
    console.log("🧠 Creating the tool-calling agent runnable...");
    const agent = createToolCallingAgent({
      llm,
      tools,
      prompt,
    });

    // 5. Wrap the agent inside an AgentExecutor
    // The executor acts as the driver loop: it runs the agent, checks if the output indicates a tool call,
    // runs the tool, appends the output to the scratchpad, and asks the model again until a final answer is reached.
    console.log("⚙️  Initializing AgentExecutor...");
    const agentExecutor = new AgentExecutor({
      agent,
      tools,
      // Setting verbose: true prints the chain execution step-by-step in the console
      verbose: true,
    });
    console.log("✅ Agent and Executor fully configured.\n");

    // --- Scenario A: Calculation Query (Single-step Tool Call) ---
    console.log("\n💬 --- SCENARIO A: Product Calculation ---");
    const queryA = "Hi! We need to paint a new testing room that has 80 square meters of total wall space. How many cans of GraviShield-500 do we need to order?";
    console.log(`User query: "${queryA}"`);
    console.log("🤖 Running agent...");
    const resultA = await agentExecutor.invoke({
      input: queryA,
      chat_history: []
    });
    console.log(`\nFinal Agent Answer:\n${resultA.output}\n`);

    // --- Scenario B: Status Check (Single-step Status Tool) ---
    console.log("\n💬 --- SCENARIO B: Chamber Status Check ---");
    const queryB = "Can you please check the telemetry status of chamber-202?";
    console.log(`User query: "${queryB}"`);
    console.log("🤖 Running agent...");
    const resultB = await agentExecutor.invoke({
      input: queryB,
      chat_history: []
    });
    console.log(`\nFinal Agent Answer:\n${resultB.output}\n`);

    // --- Scenario C: Safety Escalation (Multi-step Reasoning & Action) ---
    // In this case, the user asks to look at telemetry. The agent discovers chamber-303 is Critical (flashing red).
    // The system prompt instructs it to immediately trigger the evacuation.
    // The agent must:
    // 1. Call getChamberStatus to check telemetry.
    // 2. See "Critical / Flashing Red" status.
    // 3. Call triggerEmergencyEvacuation.
    // 4. Formulate the final safety confirmation response to the user.
    console.log("\n💬 --- SCENARIO C: Emergency Detection & Auto-Action ---");
    const queryC = "I'm hearing weird vibrations from Chamber-303. Can you check its status and let me know if we need to do anything?";
    console.log(`User query: "${queryC}"`);
    console.log("🤖 Running agent...");
    const resultC = await agentExecutor.invoke({
      input: queryC,
      chat_history: []
    });
    console.log(`\nFinal Agent Answer:\n${resultC.output}\n`);

    console.log("✅ Agent demo completed successfully!");

  } catch (error: any) {
    console.error("❌ Error running Demo 4:", error.message);
  }
}

// Rename tool mapping to match exports
const getChamberStatus = getSystemStatus;

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  runAgentDemo();
}
