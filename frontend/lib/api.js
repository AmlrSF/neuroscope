export async function api(path, opt = {}) {
  const r = await fetch("/api" + path, opt);
  let body = null;
  try { body = await r.json(); } catch {}
  if (!r.ok) {
    const msg = body?.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : `HTTP ${r.status}`;
    throw new Error(msg);
  }
  return body;
}
