import { RotateCcw } from "lucide-react";

interface HeaderBarProps {
  hasSessionData: boolean;
  isBusy: boolean;
  onClearSession: () => void;
}

export function HeaderBar({
  hasSessionData,
  isBusy,
  onClearSession,
}: HeaderBarProps) {
  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-3 sm:gap-8 px-4 sm:px-6 py-3.5 sm:py-4">
        <h1 className="min-w-0 text-[15px] sm:text-lg font-semibold leading-snug tracking-tight text-slate-900">
          Policy and Contract Q&amp;A System
        </h1>

        <nav
          aria-label="Workspace sections"
          className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600"
        >
          <a
            href="#upload-section"
            className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
          >
            Upload Documents
          </a>
          <a
            href="#question-section"
            className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
          >
            Ask Question
          </a>
          <a
            href="#answer-section"
            className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
          >
            Answer
          </a>
          <a
            href="#citations-section"
            className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
          >
            Source Citations
          </a>
        </nav>

        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={onClearSession}
            disabled={isBusy || !hasSessionData}
            className="inline-flex items-center gap-1.5 sm:gap-2 rounded-lg border border-slate-300 bg-white px-3 sm:px-4 py-2 text-xs sm:text-sm font-medium text-slate-700 hover:bg-slate-50 hover:text-slate-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 disabled:cursor-not-allowed disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
          >
            <RotateCcw className="h-3.5 w-3.5 sm:h-4 sm:w-4" aria-hidden="true" />
            <span>Clear Session</span>
          </button>
        </div>
      </div>
    </header>
  );
}
