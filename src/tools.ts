import { tool } from '@langchain/core/tools';
import { createRetrieverTool } from '@langchain/classic/tools/retriever';

import { z } from 'zod';
import { vectorStore } from './indexDocs';

export const getOffers = tool(
  () => {
    // respective platform  (backend) -> api -> get offers

    return JSON.stringify([
      { code: 'LAUNCH', dicount_percent: 30 },
      { code: 'FIRST_20', dicount_percent: 20 },
    ]);
  },
  {
    name: 'offers_query_tool',
    description: 'Call this tool to get the vailable dicount and offers',
  }
);

const retriever = vectorStore.asRetriever();

export const kbRetriverTool = createRetrieverTool(retriever, {
  name: 'retrieve_learning_knowledge_base',
  description:
    'Search and return the info about the courses, syllabus coverage, learning paths, study strategies, course recommendations, curriculum, carrier doubts, etc.',
});
