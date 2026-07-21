import * as cheerio from "cheerio";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";

export type SourceType = "url" | "text" | "pdf";

export interface DocumentSource {
  readonly type: SourceType;
  readonly name: string;
  loadText(): Promise<string>;
}

export class UrlSource implements DocumentSource {
  readonly type = "url" as const;

  constructor(
    public readonly name: string,
    private readonly url: string,
  ) {}

  async loadText() {
    const response = await fetch(this.url);

    if (!response.ok) {
      throw new Error(`Failed to fetch ${this.url}: ${response.status}`);
    }

    const html = await response.text();
    return cheerio.load(html)("body").text();
  }
}

export class TextSource implements DocumentSource {
  readonly type = "text" as const;

  constructor(
    public readonly name: string,
    private readonly content: string,
  ) {}

  async loadText() {
    return this.content;
  }
}

export const splitSourcesIntoDocuments = async (
  sources: DocumentSource[],
  options: { chunkSize?: number; chunkOverlap?: number } = {},
) => {
  const chunkSize = options.chunkSize ?? 1000;
  const chunkOverlap = options.chunkOverlap ?? 200;

  const texts = await Promise.all(
    sources.map(async (source) => ({
      source,
      text: await source.loadText(),
    })),
  );

  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize,
    chunkOverlap,
  });

  const pageContents = texts.map(({ text }) => text);
  const metadatas = texts.map(({ source }) => ({
    sourceType: source.type,
    sourceName: source.name,
  }));

  return splitter.createDocuments(pageContents, metadatas);
};
