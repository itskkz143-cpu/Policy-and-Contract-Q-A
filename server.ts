import "dotenv/config";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import express from "express";
import multer from "multer";
import { GoogleGenAI, ThinkingLevel } from "@google/genai";
import { createServer as createViteServer } from "vite";
import {
  DEFAULT_CHUNK_OVERLAP,
  DEFAULT_CHUNK_SIZE,
  DEFAULT_TOP_K,
  MIN_SIMILARITY_THRESHOLD,
  NOT_FOUND_MESSAGE,
  buildGroundedPrompt,
  cosineSimilaritySearch,
  splitTextIntoChunks,
  type DocumentChunk,
  type IndexedDocumentSummary,
} from "./src/rag/core.ts";
import {
  PdfExtractionError,
  extractTextFromPdfBuffer,
} from "./src/rag/pdfExtractor.ts";

const PORT = 3000;
const EMBEDDING_MODEL = "gemini-embedding-2";
const GENERATION_MODEL = "gemini-4-hydrogen";
const EMBEDDING_BATCH_SIZE = 3;

const SAMPLE_PDF_PATH = path.resolve(
  process.cwd(),
  "policy-contract-rag",
  "data",
  "sample_documents",
  "sample_company_policy_and_nda.pdf"
);

interface SessionStore {
  chunks: DocumentChunk[];
  vectors: number[][];
  documents: IndexedDocumentSummary[];
}

const sessions = new Map<string, SessionStore>();
const embeddingCache = new Map<string, number[]>();

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function isTransientApiError(err: unknown): boolean {
  const lower = (err instanceof Error ? err.message : String(err)).toLowerCase();
  return (
    lower.includes("429") ||
    lower.includes("503") ||
    lower.includes("unavailable") ||
    lower.includes("high demand") ||
    lower.includes("resource_exhausted") ||
    lower.includes("quota") ||
    lower.includes("rate limit")
  );
}

async function withRateLimitRetry<T>(fn: () => Promise<T>): Promise<T> {
  const delays = [1000, 2500, 4500];
  for (let attempt = 0; attempt <= delays.length; attempt += 1) {
    try {
      return await fn();
    } catch (err) {
      if (attempt < delays.length && isTransientApiError(err)) {
        await sleep(delays[attempt]);
        continue;
      }
      throw err;
    }
  }
  throw new Error("Retry attempts exhausted.");
}

function getSessionStore(sessionId: string): SessionStore {
  const key = sessionId.trim() || "default";
  let store = sessions.get(key);
  if (!store) {
    store = { chunks: [], vectors: [], documents: [] };
    sessions.set(key, store);
  }
  return store;
}

function resolveSessionId(req: express.Request): string {
  const fromHeader = req.header("x-session-id");
  const fromQuery =
    typeof req.query.sessionId === "string" ? req.query.sessionId : "";
  const fromBody =
    req.body && typeof req.body.sessionId === "string"
      ? req.body.sessionId
      : "";
  return (fromHeader || fromBody || fromQuery || "default").slice(0, 64);
}

function getGeminiClient(): GoogleGenAI {
  const apiKey = (process.env.GEMINI_API_KEY || "").trim();
  if (
    !apiKey ||
    apiKey === "MY_GEMINI_API_KEY" ||
    apiKey === "your_gemini_api_key_here"
  ) {
    const error = new Error(
      "GEMINI_API_KEY is not configured in the server environment."
    ) as Error & { statusCode?: number };
    error.statusCode = 400;
    throw error;
  }

  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

/**
 * NOTE: Never return HTTP 403, 502, 503, or 504 from Express /api routes.
 * The container's Nginx reverse proxy intercepts those status codes and
 * replaces JSON responses with /forbidden.html or /warmup.html.
 */
function translateApiError(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err);
  const lower = raw.toLowerCase();
  const explicitStatus =
    typeof err === "object" &&
    err !== null &&
    "statusCode" in err &&
    typeof (err as { statusCode?: number }).statusCode === "number"
      ? (err as { statusCode: number }).statusCode
      : undefined;

  if (explicitStatus && explicitStatus !== 403 && explicitStatus < 502) {
    return { status: explicitStatus, message: raw };
  }
  if (
    lower.includes("api_key_invalid") ||
    lower.includes("permission_denied") ||
    lower.includes("403") ||
    lower.includes("401")
  ) {
    return {
      status: 401,
      message:
        "Gemini API authentication failed. Please check your GEMINI_API_KEY in Settings > Secrets.",
    };
  }
  if (
    lower.includes("resource_exhausted") ||
    lower.includes("429") ||
    lower.includes("quota")
  ) {
    return {
      status: 429,
      message:
        "Gemini API rate limit or quota exceeded. Please wait a moment and try again.",
    };
  }
  if (
    lower.includes("503") ||
    lower.includes("unavailable") ||
    lower.includes("high demand")
  ) {
    return {
      status: 500,
      message:
        "Gemini AI is temporarily experiencing high demand. Please try again in a few seconds.",
    };
  }
  if (lower.includes("not_found") || lower.includes("404")) {
    return {
      status: 404,
      message: `Requested Gemini model was not found: ${raw}`,
    };
  }
  return { status: 500, message: raw || "Unexpected server error." };
}

async function embedSingleText(
  ai: GoogleGenAI,
  text: string,
  taskType: "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY"
): Promise<number[]> {
  const cacheKey = crypto
    .createHash("sha256")
    .update(`${EMBEDDING_MODEL}:${taskType}:${text}`)
    .digest("hex");

  const cached = embeddingCache.get(cacheKey);
  if (cached) {
    return cached;
  }

  const response = await withRateLimitRetry(() =>
    ai.models.embedContent({
      model: EMBEDDING_MODEL,
      contents: text,
      config: { taskType },
    })
  );
  const values = response.embeddings?.[0]?.values;
  if (!values || values.length === 0) {
    throw new Error("Gemini returned an empty embedding vector.");
  }
  embeddingCache.set(cacheKey, values);
  return values;
}

async function embedTexts(
  ai: GoogleGenAI,
  texts: string[],
  taskType: "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY"
): Promise<number[][]> {
  const vectors: number[][] = [];
  for (let i = 0; i < texts.length; i += EMBEDDING_BATCH_SIZE) {
    const batch = texts.slice(i, i + EMBEDDING_BATCH_SIZE);
    const batchVectors = await Promise.all(
      batch.map((text) => embedSingleText(ai, text, taskType))
    );
    vectors.push(...batchVectors);
  }
  return vectors;
}

async function indexPdfBuffers(
  store: SessionStore,
  files: Array<{ name: string; buffer: Buffer }>
): Promise<{
  processed: IndexedDocumentSummary[];
  errors: string[];
  documents: IndexedDocumentSummary[];
  totalChunks: number;
}> {
  const newChunks: DocumentChunk[] = [];
  const processed: IndexedDocumentSummary[] = [];
  const errors: string[] = [];

  for (const file of files) {
    try {
      const pages = await extractTextFromPdfBuffer(file.buffer, file.name);
      const chunks = splitTextIntoChunks(
        pages,
        DEFAULT_CHUNK_SIZE,
        DEFAULT_CHUNK_OVERLAP
      );
      if (chunks.length === 0) {
        throw new PdfExtractionError(
          `Could not extract any text chunks from "${file.name}".`
        );
      }

      newChunks.push(...chunks);
      processed.push({
        documentName: file.name,
        pages: pages.length,
        chunks: chunks.length,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      errors.push(`${file.name}: ${msg}`);
    }
  }

  if (newChunks.length > 0) {
    const ai = getGeminiClient();
    const vectors = await embedTexts(
      ai,
      newChunks.map((c) => c.text),
      "RETRIEVAL_DOCUMENT"
    );

    store.chunks.push(...newChunks);
    store.vectors.push(...vectors);
    store.documents.push(...processed);
  }

  return {
    processed,
    errors,
    documents: store.documents,
    totalChunks: store.chunks.length,
  };
}

async function startServer(): Promise<void> {
  const app = express();
  app.use(express.json({ limit: "2mb" }));

  const upload = multer({
    storage: multer.memoryStorage(),
    limits: { fileSize: 15 * 1024 * 1024, files: 10 },
  });

  app.get("/api/health", (_req, res) => {
    const hasKey = Boolean(
      process.env.GEMINI_API_KEY &&
        process.env.GEMINI_API_KEY !== "MY_GEMINI_API_KEY"
    );
    res.json({ ok: true, geminiConfigured: hasKey });
  });

  app.get("/api/documents", (req, res) => {
    const store = getSessionStore(resolveSessionId(req));
    res.json({
      documents: store.documents,
      totalChunks: store.chunks.length,
      sampleAvailable: fs.existsSync(SAMPLE_PDF_PATH),
    });
  });

  app.post("/api/documents/upload", upload.array("files"), async (req, res) => {
    try {
      const uploaded = (req.files as Express.Multer.File[] | undefined) ?? [];
      if (uploaded.length === 0) {
        res
          .status(400)
          .json({ error: "Please select at least one PDF file to upload." });
        return;
      }

      const store = getSessionStore(resolveSessionId(req));
      const result = await indexPdfBuffers(
        store,
        uploaded.map((f) => ({ name: f.originalname, buffer: f.buffer }))
      );

      res.json(result);
    } catch (err) {
      const translated = translateApiError(err);
      res.status(translated.status).json({ error: translated.message });
    }
  });

  app.post("/api/documents/load-sample", async (req, res) => {
    try {
      if (!fs.existsSync(SAMPLE_PDF_PATH)) {
        res.status(404).json({ error: "Sample PDF file was not found." });
        return;
      }
      const store = getSessionStore(resolveSessionId(req));
      const buffer = fs.readFileSync(SAMPLE_PDF_PATH);
      const result = await indexPdfBuffers(store, [
        { name: path.basename(SAMPLE_PDF_PATH), buffer },
      ]);
      res.json(result);
    } catch (err) {
      const translated = translateApiError(err);
      res.status(translated.status).json({ error: translated.message });
    }
  });

  app.post("/api/documents/clear", (req, res) => {
    const store = getSessionStore(resolveSessionId(req));
    store.chunks = [];
    store.vectors = [];
    store.documents = [];
    res.json({ documents: [], totalChunks: 0 });
  });

  app.post("/api/ask", async (req, res) => {
    try {
      const question =
        typeof req.body?.question === "string" ? req.body.question.trim() : "";
      if (!question) {
        res.status(400).json({ error: "Please enter a question." });
        return;
      }

      const store = getSessionStore(resolveSessionId(req));
      if (store.chunks.length === 0 || store.vectors.length === 0) {
        res.json({
          answer: NOT_FOUND_MESSAGE,
          sources: [],
          found: false,
        });
        return;
      }

      const ai = getGeminiClient();
      const [queryVector] = await embedTexts(ai, [question], "RETRIEVAL_QUERY");

      const candidates = cosineSimilaritySearch(
        queryVector,
        store.vectors,
        store.chunks,
        DEFAULT_TOP_K
      );
      const retrieved = candidates.filter(
        (item) => item.score >= MIN_SIMILARITY_THRESHOLD
      );

      if (retrieved.length === 0) {
        res.json({
          answer: NOT_FOUND_MESSAGE,
          sources: [],
          found: false,
        });
        return;
      }

      const { systemInstruction, userPrompt } = buildGroundedPrompt(
        question,
        retrieved
      );

      const response = await withRateLimitRetry(() =>
        ai.models.generateContent({
          model: GENERATION_MODEL,
          contents: userPrompt,
          config: {
            systemInstruction,
            thinkingConfig: {
              thinkingLevel: ThinkingLevel.LOW,
            },
          },
        })
      );

      const answerText = (response.text ?? "").trim();
      if (
        !answerText ||
        answerText.toLowerCase().includes(NOT_FOUND_MESSAGE.toLowerCase())
      ) {
        res.json({
          answer: NOT_FOUND_MESSAGE,
          sources: [],
          found: false,
        });
        return;
      }

      res.json({
        answer: answerText,
        sources: retrieved,
        found: true,
      });
    } catch (err) {
      const translated = translateApiError(err);
      res.status(translated.status).json({ error: translated.message });
    }
  });

  // Ensure unmatched /api/* endpoints return JSON rather than Vite/SPA HTML
  app.all("/api/*", (_req, res) => {
    res.status(404).json({ error: "API endpoint not found." });
  });

  // Ensure Multer and Express errors under /api/* always return JSON, never HTML
  app.use(
    "/api",
    (
      err: unknown,
      _req: express.Request,
      res: express.Response,
      _next: express.NextFunction
    ) => {
      if (err instanceof multer.MulterError) {
        if (err.code === "LIMIT_FILE_SIZE") {
          res.status(400).json({
            error: "One of the uploaded files exceeds the 15 MB per-file limit.",
          });
          return;
        }
        if (err.code === "LIMIT_FILE_COUNT") {
          res.status(400).json({
            error: "Too many files uploaded at once (maximum 10 files per batch).",
          });
          return;
        }
        res.status(400).json({ error: `File upload error: ${err.message}` });
        return;
      }

      const translated = translateApiError(err);
      res.status(translated.status).json({ error: translated.message });
    }
  );

  const isProd = process.env.NODE_ENV === "production";
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Policy & Contract Q&A server listening on port ${PORT}`);
  });
}

startServer();
