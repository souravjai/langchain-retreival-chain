import { PromptTemplate } from "@langchain/core/prompts";
import { ChatOllama, OllamaEmbeddings } from "@langchain/ollama";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { createStuffDocumentsChain } from "@langchain/classic/chains/combine_documents";
import { createRetrievalChain } from "@langchain/classic/chains/retrieval";
import { Document } from "@langchain/core/documents";
import type { DocumentSource } from "./loaders";
import { splitSourcesIntoDocuments } from "./loaders";

export interface RAGConfig {
  model?: string;
  embeddingModel?: string;
  temperature?: number;
  k?: number;
}

export const buildRAGChain = async (
  sources: DocumentSource[],
  config: RAGConfig = {},
) => {
  const docs = await splitSourcesIntoDocuments(sources);

  const embeddings = new OllamaEmbeddings({
    model: config.embeddingModel ?? "nomic-embed-text",
  });

  const vectorStore = await MemoryVectorStore.fromDocuments(docs, embeddings);
  const retriever = vectorStore.asRetriever({ k: config.k ?? 3 });

  const llm = new ChatOllama({
    model: config.model ?? "llama3.2",
    temperature: config.temperature ?? 0.2,
  });

  const prompt = PromptTemplate.fromTemplate(`Answer the user question.
    Context: {context}
    Question: {input}`);

  const combineDocsChain = await createStuffDocumentsChain({
    llm,
    prompt,
  });

  return createRetrievalChain({
    retriever,
    combineDocsChain,
  });
};

export const askQuestion = async (
  chain: Awaited<ReturnType<typeof buildRAGChain>>,
  question: string,
) => {
  const response = await chain.invoke({ input: question });
  return response.answer;
};
