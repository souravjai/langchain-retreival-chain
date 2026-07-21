import { buildRAGChain, askQuestion } from "./src/rag";
import { TextSource, UrlSource } from "./src/loaders";

const sources = [
  new UrlSource(
    "LangChain LCEL blog",
    "https://www.langchain.com/blog/langchain-expression-language",
  ),
  new TextSource(
    "Extra context",
    "LCEL stands for LangChain Expression Language. It is a declarative way to compose LangChain components.",
  ),
];

const chain = await buildRAGChain(sources);
const answer = await askQuestion(chain, "What is LCEL");

console.log(answer);
