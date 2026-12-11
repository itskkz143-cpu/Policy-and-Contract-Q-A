export class ApiRequestError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiRequestError";
    this.status = status;
  }
}

export async function parseApiResponse<T>(response: Response): Promise<T> {
  const contentType = (response.headers.get("content-type") || "").toLowerCase();
  const rawText = await response.text();
  const trimmed = rawText.trim();

  const looksLikeHtml =
    trimmed.startsWith("<!") ||
    trimmed.startsWith("<html") ||
    trimmed.startsWith("<HTML") ||
    (contentType.includes("text/html") && trimmed.length > 0);

  if (looksLikeHtml) {
    if (response.status === 413) {
      throw new ApiRequestError(
        "The uploaded PDF file is too large for the server limit. Please upload a smaller PDF or fewer files at once.",
        413
      );
    }
    if (
      response.status === 502 ||
      response.status === 503 ||
      response.status === 504
    ) {
      throw new ApiRequestError(
        `The server is temporarily unavailable or still starting up (HTTP ${response.status}). Please wait a moment and try again.`,
        response.status
      );
    }
    throw new ApiRequestError(
      `The server returned an HTML page instead of JSON (HTTP ${response.status}). Please ensure the backend API server is running.`,
      response.status
    );
  }

  if (!trimmed) {
    if (!response.ok) {
      throw new ApiRequestError(
        `Server request failed with empty response (HTTP ${response.status}).`,
        response.status
      );
    }
    return {} as T;
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    throw new ApiRequestError(
      `Received invalid JSON from server (HTTP ${response.status}).`,
      response.status
    );
  }

  if (!response.ok) {
    const errorMessage =
      typeof parsed === "object" &&
      parsed !== null &&
      "error" in parsed &&
      typeof (parsed as { error?: unknown }).error === "string"
        ? (parsed as { error: string }).error
        : `Server request failed (HTTP ${response.status}).`;
    throw new ApiRequestError(errorMessage, response.status);
  }

  return parsed as T;
}
