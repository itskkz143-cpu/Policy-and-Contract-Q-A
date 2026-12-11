import React, { useRef } from "react";
import { FileText, Loader2, Upload } from "lucide-react";
import type { IndexedDocumentSummary } from "../rag/core";

interface DocumentSidebarProps {
  selectedFiles: File[];
  indexedDocuments: IndexedDocumentSummary[];
  totalChunks: number;
  isUploading: boolean;
  uploadErrors: string[];
  uploadSuccessMessage: string | null;
  onSelectFiles: (files: File[]) => void;
  onUploadSelected: () => void;
  onLoadSample: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function DocumentSidebar({
  selectedFiles,
  indexedDocuments,
  totalChunks,
  isUploading,
  uploadErrors,
  uploadSuccessMessage,
  onSelectFiles,
  onUploadSelected,
  onLoadSample,
}: DocumentSidebarProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const fileList = event.target.files;
    if (!fileList) return;
    onSelectFiles(Array.from(fileList));
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (isUploading) return;
    const dropped = Array.from(event.dataTransfer.files);
    if (dropped.length > 0) {
      onSelectFiles(dropped);
    }
  };

  const handleDragOver = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
  };

  return (
    <aside
      id="upload-section"
      aria-label="PDF Document Upload and Index"
      className="w-full lg:w-[360px] shrink-0 border-b lg:border-b-0 lg:border-r border-slate-200 bg-white p-6"
    >
      <div className="space-y-6">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Upload PDF Documents
          </h2>
          <p className="mt-1 text-sm text-slate-600 leading-relaxed">
            Upload company policies, employee handbooks, or PDF contracts to
            index their pages for grounded Q&amp;A.
          </p>
        </div>

        <div>
          <div
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            className="flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 bg-slate-50 px-4 py-5 text-center hover:border-blue-600 hover:bg-slate-100/70 transition-colors"
          >
            <Upload className="h-6 w-6 text-slate-500" aria-hidden="true" />
            <p className="mt-2 text-sm font-medium text-slate-900">
              Drop PDF files here
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Supports multiple text-based PDFs up to 15 MB each
            </p>
            <label
              htmlFor="pdf-file-input"
              className="mt-3 inline-flex cursor-pointer items-center rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 focus-within:ring-2 focus-within:ring-blue-600"
            >
              Browse PDFs
            </label>
            <input
              ref={fileInputRef}
              id="pdf-file-input"
              type="file"
              accept=".pdf,application/pdf"
              multiple
              onChange={handleFileChange}
              disabled={isUploading}
              className="sr-only"
            />
          </div>

          {selectedFiles.length > 0 && (
            <div className="mt-3 space-y-1.5 border-t border-slate-200 pt-3">
              <div className="text-xs font-medium text-slate-700">
                Ready to process ({selectedFiles.length})
              </div>
              <ul className="space-y-1">
                {selectedFiles.map((file, index) => (
                  <li
                    key={`${file.name}-${index}`}
                    className="flex items-center justify-between gap-2 text-xs text-slate-600"
                  >
                    <span className="truncate">{file.name}</span>
                    <span className="font-mono tabular-nums text-slate-500 shrink-0">
                      {formatBytes(file.size)}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          <div className="mt-4 flex flex-col gap-2.5">
            <button
              type="button"
              onClick={() => {
                onUploadSelected();
                if (fileInputRef.current) {
                  fileInputRef.current.value = "";
                }
              }}
              disabled={isUploading || selectedFiles.length === 0}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-slate-900 px-4 py-2.5 text-sm font-medium text-white hover:bg-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 disabled:cursor-not-allowed disabled:opacity-50 transition-colors whitespace-nowrap"
            >
              {isUploading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  <span>Processing PDFs...</span>
                </>
              ) : (
                <span>Process Uploaded PDFs</span>
              )}
            </button>

            <button
              type="button"
              onClick={onLoadSample}
              disabled={isUploading}
              className="inline-flex w-full items-center justify-center rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-700 hover:bg-slate-50 hover:text-slate-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 disabled:cursor-not-allowed disabled:opacity-50 transition-colors whitespace-nowrap"
            >
              Load Sample Policy &amp; NDA
            </button>
          </div>
        </div>

        {uploadSuccessMessage && (
          <div
            role="status"
            className="rounded-lg border border-emerald-200 bg-emerald-50 px-3.5 py-2.5 text-xs text-emerald-900"
          >
            {uploadSuccessMessage}
          </div>
        )}

        {uploadErrors.length > 0 && (
          <div
            role="alert"
            className="space-y-1 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-900"
          >
            {uploadErrors.map((err, i) => (
              <p key={i}>{err}</p>
            ))}
          </div>
        )}

        <div className="border-t border-slate-200 pt-5">
          <div className="flex items-baseline justify-between">
            <h3 className="text-sm font-semibold text-slate-900">
              Indexed Documents
            </h3>
            <span className="font-mono text-xs tabular-nums text-slate-500">
              {totalChunks} chunks
            </span>
          </div>

          {indexedDocuments.length === 0 ? (
            <p className="mt-2 text-sm text-slate-500">
              No documents indexed yet. Upload a PDF or load the sample handbook
              above.
            </p>
          ) : (
            <ul className="mt-3 divide-y divide-slate-200 border-t border-slate-200">
              {indexedDocuments.map((doc, idx) => (
                <li
                  key={`${doc.documentName}-${idx}`}
                  className="flex items-start gap-2.5 py-2.5"
                >
                  <FileText
                    className="mt-0.5 h-4 w-4 shrink-0 text-slate-500"
                    aria-hidden="true"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-sm font-medium text-slate-900">
                      {doc.documentName}
                    </div>
                    <div className="mt-0.5 flex items-center gap-2 font-mono text-xs tabular-nums text-slate-500">
                      <span>{doc.pages} pages</span>
                      <span aria-hidden="true">·</span>
                      <span>{doc.chunks} chunks</span>
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </aside>
  );
}
