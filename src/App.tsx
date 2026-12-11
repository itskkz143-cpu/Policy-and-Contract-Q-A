/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useMemo, useState } from "react";
import { DocumentSidebar } from "./components/DocumentSidebar";
import { HeaderBar } from "./components/HeaderBar";
import { QAEntry, QuestionWorkspace } from "./components/QuestionWorkspace";
import type { AnswerResult, IndexedDocumentSummary } from "./rag/core";
import { parseApiResponse } from "./utils/api";

interface DocumentsListResponse {
  documents?: IndexedDocumentSummary[];
  totalChunks?: number;
}

interface UploadDocumentsResponse {
  processed?: IndexedDocumentSummary[];
  errors?: string[];
  documents?: IndexedDocumentSummary[];
  totalChunks?: number;
}

interface AskResponse {
  answer: string;
  sources?: AnswerResult["sources"];
  found?: boolean;
}

function createClientSessionId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `session-${Date.now()}`;
}

export default function App() {
  const sessionId = useMemo(() => createClientSessionId(), []);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [indexedDocuments, setIndexedDocuments] = useState<
    IndexedDocumentSummary[]
  >([]);
  const [totalChunks, setTotalChunks] = useState<number>(0);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [uploadErrors, setUploadErrors] = useState<string[]>([]);
  const [uploadSuccessMessage, setUploadSuccessMessage] = useState<string | null>(
    null
  );

  const [questionInput, setQuestionInput] = useState<string>("");
  const [isAsking, setIsAsking] = useState<boolean>(false);
  const [askError, setAskError] = useState<string | null>(null);
  const [qaHistory, setQaHistory] = useState<QAEntry[]>([]);

  useEffect(() => {
    let active = true;
    fetch(`/api/documents?sessionId=${encodeURIComponent(sessionId)}`)
      .then((res) => parseApiResponse<DocumentsListResponse>(res))
      .then((data) => {
        if (!active || !data) return;
        setIndexedDocuments(data.documents ?? []);
        setTotalChunks(data.totalChunks ?? 0);
      })
      .catch(() => {
        // Initial fetch failure is non-fatal; explicit user actions surface errors.
      });
    return () => {
      active = false;
    };
  }, [sessionId]);

  const handleUploadSelected = async () => {
    if (selectedFiles.length === 0 || isUploading) return;
    setIsUploading(true);
    setUploadErrors([]);
    setUploadSuccessMessage(null);
    setAskError(null);

    const allProcessed: IndexedDocumentSummary[] = [];
    const allErrors: string[] = [];
    const remainingFiles: File[] = [];
    let latestDocuments = indexedDocuments;
    let latestTotalChunks = totalChunks;

    try {
      // Upload one file per request to keep multipart payloads well below proxy limits
      // and give accurate per-file feedback if one PDF succeeds and another fails.
      for (const file of selectedFiles) {
        const formData = new FormData();
        formData.append("files", file, file.name);

        try {
          const response = await fetch("/api/documents/upload", {
            method: "POST",
            headers: {
              "x-session-id": sessionId,
            },
            body: formData,
          });

          const data = await parseApiResponse<UploadDocumentsResponse>(response);

          if (Array.isArray(data.documents)) {
            latestDocuments = data.documents;
            setIndexedDocuments(data.documents);
          }
          if (typeof data.totalChunks === "number") {
            latestTotalChunks = data.totalChunks;
            setTotalChunks(data.totalChunks);
          }
          if (Array.isArray(data.processed) && data.processed.length > 0) {
            allProcessed.push(...data.processed);
          } else {
            remainingFiles.push(file);
          }
          if (Array.isArray(data.errors) && data.errors.length > 0) {
            allErrors.push(...data.errors);
          }
        } catch (err) {
          remainingFiles.push(file);
          const msg =
            err instanceof Error
              ? err.message
              : "Unexpected error while uploading file.";
          allErrors.push(`${file.name}: ${msg}`);
        }
      }

      setIndexedDocuments(latestDocuments);
      setTotalChunks(latestTotalChunks);
      setUploadErrors(allErrors);
      setSelectedFiles(remainingFiles);

      if (allProcessed.length > 0) {
        const totalAddedChunks = allProcessed.reduce(
          (sum, item) => sum + item.chunks,
          0
        );
        setUploadSuccessMessage(
          `Successfully processed ${allProcessed.length} PDF(s) (${totalAddedChunks} chunks).`
        );
      } else if (allErrors.length === 0) {
        setUploadErrors(["No text could be processed from the selected PDFs."]);
      }
    } finally {
      setIsUploading(false);
    }
  };

  const handleLoadSample = async () => {
    if (isUploading) return;
    setIsUploading(true);
    setUploadErrors([]);
    setUploadSuccessMessage(null);
    setAskError(null);

    try {
      const response = await fetch("/api/documents/load-sample", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-session-id": sessionId,
        },
        body: JSON.stringify({ sessionId }),
      });

      const data = await parseApiResponse<UploadDocumentsResponse>(response);

      setIndexedDocuments(data.documents ?? []);
      setTotalChunks(data.totalChunks ?? 0);
      setUploadErrors(data.errors ?? []);

      if (Array.isArray(data.processed) && data.processed.length > 0) {
        setUploadSuccessMessage(
          "Loaded sample_company_policy_and_nda.pdf (3 pages)."
        );
      }
    } catch (err) {
      setUploadErrors([
        err instanceof Error
          ? err.message
          : "Network error while loading sample PDF.",
      ]);
    } finally {
      setIsUploading(false);
    }
  };

  const handleClearSession = async () => {
    if (isUploading || isAsking) return;
    setUploadErrors([]);
    setUploadSuccessMessage(null);
    setAskError(null);

    try {
      const response = await fetch("/api/documents/clear", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-session-id": sessionId,
        },
        body: JSON.stringify({ sessionId }),
      });
      await parseApiResponse<DocumentsListResponse>(response);
    } catch {
      // Even if server reset fails, reset client state cleanly.
    } finally {
      setSelectedFiles([]);
      setIndexedDocuments([]);
      setTotalChunks(0);
      setQaHistory([]);
      setQuestionInput("");
    }
  };

  const handleAskSubmit = async (overrideQuestion?: string) => {
    const query = (overrideQuestion ?? questionInput).trim();
    if (!query || isAsking) return;

    if (indexedDocuments.length === 0) {
      setAskError(
        "Please upload a PDF or click Load Sample Policy & NDA before asking a question."
      );
      return;
    }

    setIsAsking(true);
    setAskError(null);

    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-session-id": sessionId,
        },
        body: JSON.stringify({ question: query, sessionId }),
      });

      const data = await parseApiResponse<AskResponse>(response);

      const result: AnswerResult = {
        answer: data.answer,
        sources: data.sources ?? [],
        found: Boolean(data.found),
      };

      setQaHistory((prev) => [
        {
          id: `${Date.now()}`,
          question: query,
          result,
        },
        ...prev,
      ]);
    } catch (err) {
      setAskError(
        err instanceof Error
          ? err.message
          : "Network error while asking question."
      );
    } finally {
      setIsAsking(false);
    }
  };

  const hasSessionData =
    indexedDocuments.length > 0 ||
    qaHistory.length > 0 ||
    selectedFiles.length > 0;

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900">
      <HeaderBar
        hasSessionData={hasSessionData}
        isBusy={isUploading || isAsking}
        onClearSession={handleClearSession}
      />

      <div className="mx-auto flex w-full max-w-[1440px] flex-1 flex-col lg:flex-row">
        <DocumentSidebar
          selectedFiles={selectedFiles}
          indexedDocuments={indexedDocuments}
          totalChunks={totalChunks}
          isUploading={isUploading}
          uploadErrors={uploadErrors}
          uploadSuccessMessage={uploadSuccessMessage}
          onSelectFiles={setSelectedFiles}
          onUploadSelected={handleUploadSelected}
          onLoadSample={handleLoadSample}
        />

        <QuestionWorkspace
          questionInput={questionInput}
          hasDocuments={indexedDocuments.length > 0}
          isAsking={isAsking}
          askError={askError}
          qaHistory={qaHistory}
          onQuestionChange={setQuestionInput}
          onAskSubmit={handleAskSubmit}
        />
      </div>
    </div>
  );
}
