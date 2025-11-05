// Anthropic SDK
import { Anthropic } from "@anthropic-ai/sdk";
import {
  MessageParam,
  Tool,
} from "@anthropic-ai/sdk/resources/messages/messages.mjs";

// MCP Client
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";

// Express
import express from "express";
import type { RequestHandler } from "express";
import cors from "cors";
import dotenv from "dotenv";

dotenv.config();

const ANTHROPIC_API_KEY = process.env.ANTHROPIC_API_KEY;
if (!ANTHROPIC_API_KEY) {
  throw new Error("ANTHROPIC_API_KEY is not set");
}

interface AggregatedTool {
  tool: Tool;
  sourceClient: Client;
}

class MCPClient {
  private llm: Anthropic;
  private individualMcpClients: Array<{ client: Client, target: string }> = [];
  public tools: AggregatedTool[] = [];

  constructor() {
    this.llm = new Anthropic({
      apiKey: ANTHROPIC_API_KEY,
    });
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
      console.log(`Conectado ao servidor MCP: ${serverTarget}`);

      // Re-aggregate all tools
      await this.updateAggregatedTools();

      console.log(
        "Ferramentas agregadas de todos os servidores:",
        this.tools.map(({ tool }) => tool.name)
      );

    } catch (e) {
      console.log(`Falha ao conectar ao servidor MCP ${serverTarget}: `, e);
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
            input_schema: tool.inputSchema,
          },
          sourceClient: client,
        });
      }
    }
  }

  async processQuery(query: string) {
    const messages: MessageParam[] = [
      {
        role: "user",
        content: query,
      },
    ];

    const anthropicTools = this.tools.map(aggTool => aggTool.tool);

    const response = await this.llm.messages.create({
      model: "claude-3-5-sonnet-20241022",
      max_tokens: 1000,
      messages,
      tools: anthropicTools, // Passa as ferramentas agregadas para o LLM
    });

    const finalText = [];
    const toolResults = [];

    for (const content of response.content) {
      if (content.type === "text") {
        finalText.push(content.text);
      } else if (content.type === "tool_use") {
        const toolName = content.name;
        const toolArgs = content.input as { [x: string]: unknown } | undefined;

        // Encontra o cliente de origem para esta ferramenta
        const aggregatedTool = this.tools.find(t => t.tool.name === toolName);
        if (!aggregatedTool) {
          throw new Error(`Ferramenta ${toolName} não encontrada em nenhum servidor conectado.`);
        }

        const result = await aggregatedTool.sourceClient.callTool({ // Chama a ferramenta no cliente de origem
          name: toolName,
          arguments: toolArgs,
        });
        toolResults.push(result);
        finalText.push(
          `[Chamando ferramenta ${toolName} com argumentos ${JSON.stringify(toolArgs)}]`
        );

        messages.push({
          role: "user",
          content: result.content as string,
        });

        const newResponse = await this.llm.messages.create({
          model: "claude-3-5-sonnet-20241022",
          max_tokens: 1000,
          messages,
        });

        finalText.push(
          newResponse.content[0].type === "text" ? newResponse.content[0].text : ""
        );
      }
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

        const response = await mcpClient.processQuery(query);
        res.json({ response });
      } catch (error) {
        console.error('Erro ao processar a query:', error);
        res.status(500).json({ error: 'Falha ao processar a query' });
      }
    };
    app.post('/chat', chatHandler);

    app.listen(port, () => {
      console.log(`Servidor rodando na porta ${port}`);
      console.log(`Verificação de saúde: http://localhost:${port}/health`);
      console.log(`Endpoint de chat: http://localhost:${port}/chat`);
    });

    // Handle graceful shutdown
    process.on('SIGTERM', async () => {
      console.log('SIGTERM recebido. Desligando graciosamente...');
      await mcpClient.cleanup();
      process.exit(0);
    });

  } catch (error) {
    console.error('Falha ao iniciar o servidor:', error);
    process.exit(1);
  }
}

main();