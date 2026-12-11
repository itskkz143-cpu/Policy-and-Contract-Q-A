import React from "react";
import { Loader2, Send } from "lucide-react";
import type { AnswerResult } from "../rag/core";

export interface QAEntry {
  id: string;
  question: string;
  result: AnswerResult;
}

interface QuestionWorkspaceProps {
  questionInput: string;
  hasDocuments: boolean;
  isAsking: boolean;
  askError: string | null;
  qaHistory: QAEntry[];
  onQuestionChange: (value: string) => void;
  onAskSubmit: (questionText?: string) => void;
}

const SAMPLE_QUESTIONS = [
  "How many days of paid annual leave and sick leave do employees get?",
  "What is the home office stipend and when must a lost laptop be reported?",
  "How long do NDA confidentiality obligations last after termination?",
  "Does the company cover gym memberships or dental insurance?",
];

export function QuestionWorkspace({
  questionInput,
  hasDocuments,
  isAsking,
  askError,
  qaHistory,
  onQuestionChange,
  onAskSubmit,
}: QuestionWorkspaceProps) {
  const latestEntry = qaHistory.length > 0 ? qaHistory[0] : null;
  const previousEntries = qaHistory.slice(1);

  const handleSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    onAskSubmit();
  };

  return (
    <main className="flex-1 bg-slate-50 p-6 lg:p-8">
      <div className="mx-auto max-w-4xl space-y-6">
        <section
          id="question-section"
          aria-labelledby="question-heading"
          className="rounded-lg border border-slate-200 bg-white p-6"
        >
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2
              id="question-heading"
              className="text-base font-semibold text-slate-900"
            >
              Ask a Question
            </h2>
            <span className="text-xs text-slate-500">
              Answers are strictly grounded in your uploaded documents
            </span>
          </div>

          <form onSubmit={handleSubmit} className="mt-4">
            <label htmlFor="question-input" className="sr-only">
              Enter your question about the uploaded policies or contracts
            </label>
            <div className="flex flex-col gap-3 sm:flex-row sm:items-stretch">
              <input
                id="question-input"
                type="text"
                value={questionInput}
                onChange={(e) => onQuestionChange(e.target.value)}
                placeholder="Ask about leave limits, termination notice, confidentiality clauses..."
                disabled={isAsking}
                className="flex-1 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/20 disabled:bg-slate-50"
              />
              <button
                type="submit"
                disabled={isAsking || !questionInput.trim()}
                className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-700 px-5 py-2.5 text-sm font-medium text-white hover:bg-blue-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 disabled:cursor-not-allowed disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
              >
                {isAsking ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                    <span>Searching...</span>
                  </>
                ) : (
                  <>
                    <Send className="h-4 w-4" aria-hidden="true" />
                    <span>Ask</span>
                  </>
                )}
              </button>
            </div>
          </form>

          {hasDocuments && (
            <div className="mt-4 border-t border-slate-100 pt-3">
              <div className="text-xs font-medium text-slate-500">
                Try a sample question:
              </div>
              <div className="mt-1.5 flex flex-col items-start gap-1">
                {SAMPLE_QUESTIONS.map((sample) => (
                  <button
                    key={sample}
                    type="button"
                    disabled={isAsking}
                    onClick={() => {
                      onQuestionChange(sample);
                      onAskSubmit(sample);
                    }}
                    className="text-left text-xs text-blue-700 hover:text-blue-900 hover:underline focus-visible:outline-none focus-visible:underline disabled:opacity-50"
                  >
                    {sample}
                  </button>
                ))}
              </div>
            </div>
          )}

          {askError && (
            <div
              role="alert"
              className="mt-4 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-900"
            >
              {askError}
            </div>
          )}
        </section>

        <section
          id="answer-section"
          aria-labelledby="answer-heading"
          className="rounded-lg border border-slate-200 bg-white p-6"
        >
          <div className="flex items-baseline justify-between gap-4 border-b border-slate-200 pb-3">
            <h2
              id="answer-heading"
              className="text-base font-semibold text-slate-900"
            >
              Answer
            </h2>
            {latestEntry && (
              <span className="text-xs text-slate-500 truncate max-w-md">
                Question: {latestEntry.question}
              </span>
            )}
          </div>

          <div className="mt-4">
            {isAsking ? (
              <div className="flex items-center gap-2.5 text-sm text-slate-600">
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                <span>
                  Searching document embeddings and generating a cited response...
                </span>
              </div>
            ) : latestEntry ? (
              <div className="space-y-3">
                <p className="text-[15px] leading-relaxed text-slate-800 whitespace-pre-line">
                  {latestEntry.result.answer}
                </p>
                {!latestEntry.result.found && (
                  <p className="text-xs text-slate-500">
                    No matching clause was found above the confidence threshold in
                    the currently indexed PDFs.
                  </p>
                )}
              </div>
            ) : (
              <p className="text-sm text-slate-500 leading-relaxed">
                Your grounded answer will appear here after you upload a policy
                or contract PDF and submit a question. If an answer is not in
                your uploaded files, the system responds with:{" "}
                <span className="font-medium text-slate-700">
                  &ldquo;The information is not available in the uploaded
                  documents.&rdquo;
                </span>
              </p>
            )}
          </div>
        </section>

        <section
          id="citations-section"
          aria-labelledby="citations-heading"
          className="rounded-lg border border-slate-200 bg-white p-6"
        >
          <div className="flex items-baseline justify-between gap-4 border-b border-slate-200 pb-3">
            <h2
              id="citations-heading"
              className="text-base font-semibold text-slate-900"
            >
              Source Citations
            </h2>
            <span className="font-mono text-xs tabular-nums text-slate-500">
              {latestEntry ? `${latestEntry.result.sources.length} passages` : "0 passages"}
            </span>
          </div>

          <div className="mt-4">
            {latestEntry && latestEntry.result.sources.length > 0 ? (
              <div className="divide-y divide-slate-200">
                {latestEntry.result.sources.map((item, idx) => (
                  <article key={item.chunk.chunkId} className="py-4 first:pt-0 last:pb-0">
                    <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
                      <span className="font-semibold text-slate-900">
                        Source {idx + 1}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span className="font-medium text-slate-800">
                        {item.chunk.documentName}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono tabular-nums">
                        Page {item.chunk.pageNumber}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono tabular-nums text-slate-500">
                        Similarity {item.score.toFixed(3)}
                      </span>
                    </div>
                    <p className="mt-2 text-sm leading-relaxed text-slate-700">
                      {item.chunk.text}
                    </p>
                  </article>
                ))}
              </div>
            ) : (
              <p className="text-sm text-slate-500 leading-relaxed">
                Relevant source excerpts, document filenames, page numbers, and
                cosine similarity scores will be listed here when an answer is
                found.
              </p>
            )}
          </div>
        </section>

        {previousEntries.length > 0 && (
          <section
            aria-label="Previous questions"
            className="rounded-lg border border-slate-200 bg-white p-6"
          >
            <h3 className="border-b border-slate-200 pb-3 text-sm font-semibold text-slate-900">
              Previous Questions ({previousEntries.length})
            </h3>
            <div className="mt-3 divide-y divide-slate-200">
              {previousEntries.map((entry) => (
                <div key={entry.id} className="py-3 first:pt-0 last:pb-0">
                  <div className="text-sm font-medium text-slate-900">
                    {entry.question}
                  </div>
                  <p className="mt-1 text-sm text-slate-600">
                    {entry.result.answer}
                  </p>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
    </main>
  );
}
