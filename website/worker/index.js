// Only /api/* reaches this code; every other path is served from dist/.
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname !== "/api/waitlist") return new Response("Not found", { status: 404 });
    if (request.method !== "POST") return new Response("Use POST", { status: 405 });
    // Refuse forms posted from other sites.
    const origin = request.headers.get("origin");
    if (origin && origin !== url.origin) return new Response("Forbidden", { status: 403 });
    // Five tries a minute from one address is plenty for a person.
    const who = request.headers.get("cf-connecting-ip") ?? "local";
    if (env.LIMIT && !(await env.LIMIT.limit({ key: who })).success) {
      return new Response("Too many tries. Wait a minute.", { status: 429 });
    }
    let email;
    try {
      email = String((await request.json()).email).trim().toLowerCase();
    } catch {
      return new Response("Bad request", { status: 400 });
    }
    if (email.length > 254 || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
      return new Response("Not an email address", { status: 400 });
    }
    await env.DB.prepare("INSERT OR IGNORE INTO waitlist (email, joined) VALUES (?, date('now'))").bind(email).run();
    return Response.json({ ok: true });
  },
};
