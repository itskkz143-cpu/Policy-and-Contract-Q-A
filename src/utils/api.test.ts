import test from "node:test";
import assert from "node:assert/strict";
import { ApiRequestError, parseApiResponse } from "./api.ts";

test("parseApiResponse parses valid JSON response", async () => {
  const res = new Response(JSON.stringify({ ok: true, totalChunks: 6 }), {
    status: 200,
    headers: { "content-type": "application/json; charset=utf-8" },
  });

  const data = await parseApiResponse<{ ok: boolean; totalChunks: number }>(res);
  assert.deepEqual(data, { ok: true, totalChunks: 6 });
});

test("parseApiResponse converts HTML <!doctype html> response into clear ApiRequestError", async () => {
  const html = "<!doctype html><html><body>Warmup</body></html>";
  const res = new Response(html, {
    status: 503,
    headers: { "content-type": "text/html" },
  });

  await assert.rejects(
    () => parseApiResponse(res),
    (err: unknown) =>
      err instanceof ApiRequestError &&
      err.status === 503 &&
      err.message.includes("HTTP 503")
  );
});

test("parseApiResponse handles Vite SPA HTML fallback with 200 status", async () => {
  const html = "<!doctype html><html><head><title>App</title></head></html>";
  const res = new Response(html, {
    status: 200,
    headers: { "content-type": "text/html" },
  });

  await assert.rejects(
    () => parseApiResponse(res),
    (err: unknown) =>
      err instanceof ApiRequestError &&
      err.message.includes("HTML page instead of JSON")
  );
});

test("parseApiResponse surfaces JSON error field on non-ok response", async () => {
  const res = new Response(
    JSON.stringify({ error: "No selectable text was found in scan.pdf." }),
    {
      status: 422,
      headers: { "content-type": "application/json" },
    }
  );

  await assert.rejects(
    () => parseApiResponse(res),
    (err: unknown) =>
      err instanceof ApiRequestError &&
      err.status === 422 &&
      err.message === "No selectable text was found in scan.pdf."
  );
});
