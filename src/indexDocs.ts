import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { OpenAIEmbeddings } from '@langchain/openai';
import { PineconeStore } from '@langchain/pinecone';
import { Pinecone as PineconeClient } from '@pinecone-database/pinecone';

console.log('Bootstrapping embeddings and Pinecone client...');

const embeddings = new OpenAIEmbeddings({
  model: 'text-embedding-3-small',
  apiKey: process.env.OPENAI_API_KEY!,
});

const pinecone = new PineconeClient({
  apiKey: process.env.PINECONE_API_KEY!,
});

// console.log('PINECONE_API_KEY present?', !!process.env.PINECONE_API_KEY);

const pineconeIndexEnv = process.env.PINECONE_INDEX_NAME;
if (!pineconeIndexEnv) {
  throw new Error(
    'Missing PINECONE_INDEX_NAME environment variable. Please set it in your .env to the name of an existing Pinecone index.'
  );
}
const pineconeIndex = pinecone.index(pineconeIndexEnv);

export const vectorStore = await PineconeStore.fromExistingIndex(embeddings, {
  pineconeIndex,
  maxConcurrency: 5,
});

export async function indexTheDocument(filePath: string) {
  console.log('Starting indexing for file:', filePath);
  const loader = new PDFLoader(filePath, { splitPages: false });
  console.log('Loading PDF...');
  const doc = await loader.load();
  console.log('PDF loaded. Number of documents:', doc.length);
  if (!doc.length || !doc[0]?.pageContent) {
    throw new Error('PDF loader returned no content to index');
  }

  const [firstDoc] = doc;

  // console.log(doc[0].pageContent);

  const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 500,
    chunkOverlap: 100,
  });

  const text = await textSplitter.splitText(firstDoc.pageContent);
  console.log('Text split into chunks. Chunk count:', text.length);

  const documents = text.map((chunk) => {
    return {
      pageContent: chunk,
      metadata: firstDoc.metadata,
    };
  });

  console.log('Adding documents to vector store...');
  await vectorStore.addDocuments(documents);
  console.log('Done ✅ Indexed all chunks into Pinecone.');

  // console.log(documents);
}

// indexTheDocument('cg-internal-docs.pdf');
