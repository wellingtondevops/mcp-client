// Google Generative AI SDK
import {
  GoogleGenerativeAI,
  HarmBlockThreshold,
  HarmCategory,
  Part,
  Content,
  FunctionCall,
  FunctionResponse,
} from "@google/generative-ai";

// MCP Client
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { Tool as MCPTool } from "@modelcontextprotocol/sdk/types.js"; // Renomeado para evitar conflito

// Express
import express from "express";
import type { RequestHandler } from "express";
import cors from "cors";
import dotenv from "dotenv";

dotenv.config();

const GEMINI_API_KEY = process.env.GEMINI_API_KEY as string;
if (!GEMINI_API_KEY) {
  throw new Error("GEMINI_API_KEY is not set");
}

// Interface para agregar ferramentas do MCP com o cliente de origem
interface AggregatedTool {
  tool: MCPTool; // Ferramenta do MCP SDK
  sourceClient: Client;
}

// Função auxiliar para limpar o esquema para o Gemini
function sanitizeSchemaForGemini(schema: any): any {
  if (!schema || typeof schema !== 'object') {
    return schema;
  }
  const newSchema = { ...schema };
  
  delete newSchema.$schema;
  delete newSchema.additionalProperties;
  
  if (newSchema.properties) {
    for (const key in newSchema.properties) {
      newSchema.properties[key] = sanitizeSchemaForGemini(newSchema.properties[key]);
    }
  }
  return newSchema;
}


class MCPClient {
  private llm: GoogleGenerativeAI;
  private individualMcpClients: Array<{ client: Client, target: string }> = [];
  public tools: AggregatedTool[] = [];

  constructor() {
    this.llm = new GoogleGenerativeAI(GEMINI_API_KEY);
  }

  async addServer(serverTarget: string) {
    try {
      let transport;
      let currentClient;

      let isLocalFile = false;
      try {
        new URL(serverTarget);
      } catch {
        isLocalFile = true;
      }

      if (isLocalFile) {
        const isJs = serverTarget.endsWith(".js");
        const isPy = serverTarget.endsWith(".py");
        if (!isJs && !isPy) {
          throw new Error("Server script must be a .js or .py file");
        }
        const command = isPy
          ? process.platform === "win32"
            ? "python"
            : "python3"
          : process.execPath;

        transport = new StdioClientTransport({
          command,
          args: [serverTarget],
        });
      } else {
        const url = new URL(serverTarget);
        transport = new StreamableHTTPClientTransport(url);
      }
      
      currentClient = new Client({ name: `mcp-client-${serverTarget}`, version: "1.0.0" });
      await currentClient.connect(transport);

      this.individualMcpClients.push({ client: currentClient, target: serverTarget });
      console.log(`\n\u{1F50C} Conectado ao servidor MCP: ${serverTarget}`);

      await this.updateAggregatedTools();

      console.log(
        `\u{1F527} Ferramentas agregadas (${this.tools.length}): ${this.tools.map(({ tool }) => tool.name).join(', ')}`
      );

    } catch (e) {
      console.log(`\u{274C} Falha ao conectar ao servidor MCP ${serverTarget}: `, e);
      throw e;
    }
  }

  private async updateAggregatedTools() {
    this.tools = [];
    for (const { client } of this.individualMcpClients) {
      const toolsResult = await client.listTools();
      for (const tool of toolsResult.tools) {
        this.tools.push({
          tool: {
            name: tool.name,
            description: tool.description,
            inputSchema: tool.inputSchema,
          },
          sourceClient: client,
        });
      }
    }
  }

  async processQuery(query: string) {
    console.log(`\n======================================================`);
    console.log(`\u{1F4AC} USER QUERY: "${query}"`);
    console.log(`======================================================`);
    
    const model = this.llm.getGenerativeModel({
      model: "gemini-2.5-flash",
      safetySettings: [
        { category: HarmCategory.HARM_CATEGORY_HARASSMENT, threshold: HarmBlockThreshold.BLOCK_NONE },
        { category: HarmCategory.HARM_CATEGORY_HATE_SPEECH, threshold: HarmBlockThreshold.BLOCK_NONE },
        { category: HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT, threshold: HarmBlockThreshold.BLOCK_NONE },
        { category: HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, threshold: HarmBlockThreshold.BLOCK_NONE },
      ],
    });

    const chat = model.startChat({
      history: [],
      tools: [{
        functionDeclarations: this.tools.map(aggregatedTool => ({
          name: aggregatedTool.tool.name,
          description: aggregatedTool.tool.description || '',
          parameters: sanitizeSchemaForGemini(aggregatedTool.tool.inputSchema) as any,
        })),
      }],
    });

    let result = await chat.sendMessage(query);
    const finalText: string[] = [];
    
    let currentFunctionCalls = result.response.functionCalls();
    let iteration = 1;

    // Loop de execução de ferramentas
    while (currentFunctionCalls && currentFunctionCalls.length > 0) {
      console.log(`\n--- TOOL EXECUTION CYCLE #${iteration} ---`);
      
      const functionCalls = currentFunctionCalls;
      const functionResponses: Part[] = [];

      for (const call of functionCalls) {
        const toolName = call.name;
        const toolArgs = call.args as { [x: string]: unknown } | undefined;

        console.log(`\u{1F5E3} Gemini calls: ${toolName}(${JSON.stringify(toolArgs)})`);

        const aggregatedTool = this.tools.find(t => t.tool.name === toolName);
        if (!aggregatedTool) {
          throw new Error(`Ferramenta ${toolName} não encontrada.`);
        }

        try {
            const toolResponse = await aggregatedTool.sourceClient.callTool({
                name: toolName,
                arguments: toolArgs,
            });

            let functionResponsePayload: Record<string, unknown>;

            if (typeof toolResponse.content === 'object' && toolResponse.content !== null) {
                if (Array.isArray(toolResponse.content)) {
                    functionResponsePayload = { results: toolResponse.content };
                } else {
                    functionResponsePayload = toolResponse.content as Record<string, unknown>;
                }
            } else {
                functionResponsePayload = { result: toolResponse.content }; 
            }
            
            console.log(`\u{2328} Tool response: ${JSON.stringify(functionResponsePayload)}`);

            const responsePart: Part = {
                functionResponse: {
                    name: toolName,
                    response: functionResponsePayload,
                },
            };
            functionResponses.push(responsePart);

        } catch (e) {
            console.error(`\u{274C} Tool error: ${toolName} failed:`, e);
            const errorPayload: Record<string, unknown> = { error: `Execution failed for tool ${toolName}`, details: (e as Error).message };
            
            const errorPart: Part = {
                functionResponse: {
                    name: toolName,
                    response: errorPayload,
                },
            };
            functionResponses.push(errorPart);
        }
      }
      
      console.log(`--- Sending ${functionResponses.length} responses back to Gemini ---`);

      result = await chat.sendMessage(functionResponses);
      currentFunctionCalls = result.response.functionCalls(); 
      iteration++;
    }

    // 3. Processa e loga a resposta final do Gemini
    const parts = result.response.candidates?.[0]?.content?.parts;
    
    if (parts) {
      console.log(`\n\u{1F4BB} GEMINI FINAL RESPONSE:`);
      for (const part of parts) {
        if (part.text) {
          console.log(part.text);
          finalText.push(part.text);
        }
      }
      console.log(`======================================================`);
    }

    return finalText.join("\n");
  }

  async cleanup() {
    for (const { client } of this.individualMcpClients) {
      await client.close();
    }
  }
}

async function main() {
  if (process.argv.length < 3) {
    console.log("Uso: node index.ts <caminho_do_script_do_servidor_ou_url> [outros_servidores_ou_urls...]");
    return;
  }

  const app = express();
  const port = process.env.PORT || 3000;

  // Middleware
  app.use(cors());
  app.use(express.json());

  const mcpClient = new MCPClient();

  try {
    const serverTargets = process.argv.slice(2);
    for (const target of serverTargets) {
      await mcpClient.addServer(target);
    }

    // Health check endpoint
    const healthCheck: RequestHandler = (req, res) => {
      res.json({ status: 'ok', tools: mcpClient.tools.map(t => t.tool.name) });
    };
    app.get('/health', healthCheck);

    // LLM interaction endpoint
    const chatHandler: RequestHandler = async (req, res) => {
      try {
        const { query } = req.body;
        if (!query) {
          res.status(400).json({ error: 'Query is required' });
          return;
        }

        // Loga a requisição recebida
        console.log(`\n\u{1F4E5} Requisição POST recebida em /chat:`);
        console.log(`\u{1F50D} Query: ${query}`);

        const response = await mcpClient.processQuery(query);
        
        // Loga a resposta enviada de volta ao cliente HTTP
        console.log(`\u{1F4E4} Enviando resposta HTTP de volta.`);
        
        res.json({ response });
      } catch (error) {
        console.error('\n\u{274C} ERRO GERAL ao processar a query:', error);
        res.status(500).json({ error: 'Falha ao processar a query' });
      }
    };
    app.post('/chat', chatHandler);

    app.listen(port, () => {
      console.log(`\n\u{1F3C1} Servidor rodando na porta ${port}`);
      console.log(`\u{1F4D8} Verificação de saúde: http://localhost:${port}/health`);
      console.log(`\u{1F4AC} Endpoint de chat: http://localhost:${port}/chat`);
    });

    // Handle graceful shutdown
    process.on('SIGTERM', async () => {
      console.log('\nSIGTERM recebido. Desligando graciosamente...');
      await mcpClient.cleanup();
      process.exit(0);
    });

  } catch (error) {
    console.error('\n\u{1F4A5} Falha ao iniciar o servidor:', error);
    process.exit(1);
  }
}

main();