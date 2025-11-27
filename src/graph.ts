import { END, MemorySaver, StateGraph } from '@langchain/langgraph';
import { StateAnnotation } from './state';
import { ToolNode } from '@langchain/langgraph/prebuilt';
import { model } from './models';
import { getOffers, kbRetriverTool } from './tools';
import type { AIMessage } from '@langchain/core/messages';
import readline from 'readline/promises';

// Marketing Tools
const marketingTools = [getOffers];
const marketingToolNode = new ToolNode(marketingTools);

// Learning Tools
const learningTools = [kbRetriverTool];
const learningToolNode = new ToolNode(learningTools);

async function frontDeskSupport(state: typeof StateAnnotation.State) {
  // First, categorize the user's question to determine routing
  const CATEGORIZATION_SYSTEM_PROMPT = `You are an expert customer support routing system for Coder's Gyan, an ed-tech company.
Your job is to analyze the user's question and determine which team should handle it.
Categorize the user's question based on the following criteria:
- MARKETING: Questions about promo codes, discounts, offers, special campaigns, pricing, deals
- LEARNING: Questions about courses, syllabus coverage, learning paths, study strategies, course recommendations, curriculum
- RESPOND: General inquiries, greetings, basic questions that don't require specialized teams`;

  const CATEGORIZATION_HUMAN_PROMPT = `Based on the conversation history, determine which team should handle this user's query.
Respond with a JSON object containing a single key "nextRepresentative" with one of these values:
- "MARKETING" if the query is about marketing/pricing/promotions
- "LEARNING" if the query is about courses/learning/curriculum
- "RESPOND" if it's a general inquiry that can be handled conversationally`;

  const categorizationResponse = await model.invoke(
    [
      {
        role: 'system',
        content: CATEGORIZATION_SYSTEM_PROMPT,
      },
      ...state.messages,
      {
        role: 'user',
        content: CATEGORIZATION_HUMAN_PROMPT,
      },
    ],
    {
      response_format: {
        type: 'json_object',
      },
    }
  );

  const categorizationOutput = JSON.parse(
    categorizationResponse.content as string
  );

  const nextRep = categorizationOutput.nextRepresentative || 'RESPOND';

  // If routing is needed, provide a transfer message
  let supportResponse;
  if (nextRep === 'MARKETING' || nextRep === 'LEARNING') {
    const teamName = nextRep === 'MARKETING' ? 'marketing' : 'learning support';
    supportResponse = {
      role: 'assistant',
      content: `I'll transfer you to our ${teamName} team. Please hold for a moment while I connect you.`,
    };
  } else {
    // Handle conversationally
    const SYSTEM_PROMPT = `You are frontline support staff for Coder's Gyan, an ed-tech company that helps software developers excel in their careers through practical web development and Generative AI courses. Be concise and helpful in your responses. Answer general questions conversationally.`;

    const conversationResponse = await model.invoke([
      {
        role: 'system',
        content: SYSTEM_PROMPT,
      },
      ...state.messages,
    ]);

    supportResponse = conversationResponse;
  }

  return {
    messages: [supportResponse],
    nextRepresentative: nextRep,
  };
}
async function marketingSupport(state: typeof StateAnnotation.State) {
  // Logic for frontdesk support

  const llmWithTools = model.bindTools(marketingTools);

  const SYSTEM_PROMPT = `You are a marketing expert for Coder's Gyan, an ed-tech company that helps software developers excel in their careers through practical web development and Generative AI courses. Be concise and helpful in your responses.
  Please note that you are soecualize in handling about promo codes, discounts, offers, special campaigns, pricing, deals.
  Answer general questions conversationally.
  Always answer in the friendly and engaging tone.
  Important: Anwer only in the given context, else say "I don't have the information you are looking for." `;

  let trimmedHistory = state.messages;

  if (trimmedHistory.at(-1)?.getType() === 'ai') {
    trimmedHistory = trimmedHistory.slice(0, -1);
  }
  const marketingResponse = await llmWithTools.invoke([
    {
      role: 'system',
      content: SYSTEM_PROMPT,
    },
    ...trimmedHistory,
  ]);

  // console.log('handling by Marketing team......');

  return {
    messages: [marketingResponse],
  };
}
async function learningSupport(state: typeof StateAnnotation.State) {
  const SYSTEM_PROMPT = `You are a learning expert for Coder's Gyan, an ed-tech company that helps software developers excel in their careers through practical web development and Generative AI courses. Be concise and helpful in your responses.
  Please note that you are soecualize in handling about courses, syllabus coverage, learning paths, study strategies, course recommendations, curriculum.
  Answer general questions conversationally.
  Always answer in the friendly and engaging tone.
  Important: Anwer only in the given context and refer the document only, else say "I don't have the information you are looking for."
    MostImporttant: Call the retrieve_learning_knowledge_base maximum 3 times, else say "I don't have the information you are looking for."
  `;

  let trimmedHistory = state.messages;

  if (trimmedHistory.at(-1)?.getType() === 'ai') {
    trimmedHistory = trimmedHistory.slice(0, -1);
  }

  const llmWithTools = model.bindTools(learningTools);

  const learningResponse = await llmWithTools.invoke([
    {
      role: 'system',
      content: SYSTEM_PROMPT,
    },
    ...trimmedHistory,
  ]);

  return { messages: [learningResponse] };
}

function whiIsNext(state: typeof StateAnnotation.State) {
  const nextRep = state.nextRepresentative?.toUpperCase() || 'RESPOND';

  if (nextRep === 'MARKETING') {
    return 'marketingSupport';
  } else if (nextRep === 'LEARNING') {
    return 'learningSupport';
  } else {
    return '__end__';
  }
}

function isMarketingTool(state: typeof StateAnnotation.State) {
  const lastMessages = state.messages[state.messages.length - 1] as AIMessage;

  if (lastMessages.tool_calls?.length) {
    return 'marketingTools';
  }

  return '__end__';
}

function isLearningTool(state: typeof StateAnnotation.State) {
  const lastMessages = state.messages[state.messages.length - 1] as AIMessage;

  if (lastMessages.tool_calls?.length) {
    return 'learningTools';
  }

  return '__end__';
}

const graph = new StateGraph(StateAnnotation)
  .addNode('frontDeskSupport', frontDeskSupport)
  .addNode('marketingSupport', marketingSupport)
  .addNode('learningSupport', learningSupport)
  .addNode('marketingTools', marketingToolNode)
  .addNode('learningTools', learningToolNode)
  .addEdge('__start__', 'frontDeskSupport')
  .addEdge('marketingTools', 'marketingSupport')
  .addEdge('learningTools', 'learningSupport')
  .addConditionalEdges('frontDeskSupport', whiIsNext, {
    marketingSupport: 'marketingSupport',
    learningSupport: 'learningSupport',
    __end__: '__end__',
  })
  .addConditionalEdges('marketingSupport', isMarketingTool, {
    marketingTools: 'marketingTools',
    __end__: END,
  })
  .addConditionalEdges('learningSupport', isLearningTool, {
    learningTools: 'learningTools',
    __end__: END,
  });

const app = graph.compile({ checkpointer: new MemorySaver() });

// invoke

async function main() {
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  while (true) {
    const query = await rl.question('You: ');

    if (query === '/bye') break;

    const state = await app.invoke(
      {
        messages: [
          {
            role: 'user',
            content: query,
          },
        ],
      },
      {
        configurable: { thread_id: '1' },
      }
    );

    console.log(
      'Assistant: ',
      state.messages[state.messages.length - 1]?.content
    );
  }
  rl.close();
}

main();
