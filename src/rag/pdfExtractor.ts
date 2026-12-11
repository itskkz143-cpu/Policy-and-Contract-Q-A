import * as pdfjs from "pdfjs-dist/legacy/build/pdf.mjs";
import { normalizePageText, validatePdfFilename, type PageText } from "./core.ts";

export class PdfExtractionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PdfExtractionError";
  }
}

export async function extractTextFromPdfBuffer(
  fileBuffer: Buffer | Uint8Array,
  documentName: string
): Promise<PageText[]> {
  try {
    validatePdfFilename(documentName);
  } catch (err) {
    throw new PdfExtractionError(
      err instanceof Error ? err.message : "Unsupported file type."
    );
  }

  if (!fileBuffer || fileBuffer.byteLength === 0) {
    throw new PdfExtractionError(
      `The file "${documentName}" is empty (0 bytes) and cannot be processed.`
    );
  }

  const data =
    fileBuffer instanceof Uint8Array
      ? new Uint8Array(fileBuffer)
      : new Uint8Array(fileBuffer);

  let pdfDoc: Awaited<ReturnType<typeof pdfjs.getDocument>["promise"]>;
  try {
    const loadingTask = pdfjs.getDocument({
      data,
      useWorkerFetch: false,
      useSystemFonts: true,
    });
    pdfDoc = await loadingTask.promise;
  } catch {
    throw new PdfExtractionError(
      `Could not open "${documentName}". It may be corrupted or not a valid PDF.`
    );
  }

  const pages: PageText[] = [];

  try {
    if (pdfDoc.numPages === 0) {
      throw new PdfExtractionError(
        `The PDF "${documentName}" contains 0 pages.`
      );
    }

    for (let pageNumber = 1; pageNumber <= pdfDoc.numPages; pageNumber += 1) {
      const page = await pdfDoc.getPage(pageNumber);
      const textContent = await page.getTextContent();
      const rawText = textContent.items
        .map((item) => ("str" in item ? item.str : ""))
        .join(" ");

      const cleanedText = normalizePageText(rawText);
      if (cleanedText) {
        pages.push({
          documentName,
          pageNumber,
          text: cleanedText,
        });
      }
    }
  } finally {
    await pdfDoc.cleanup();
  }

  if (pages.length === 0) {
    throw new PdfExtractionError(
      `No selectable text was found in "${documentName}". If this is a scanned image PDF, please run OCR before uploading.`
    );
  }

  return pages;
}
