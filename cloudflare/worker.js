export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const cors = {
      "access-control-allow-origin": "*",
      "access-control-allow-methods": "GET,POST,OPTIONS",
      "access-control-allow-headers": "authorization,content-type,x-telegram-bot-api-secret-token"
    };
    const json = (data, status = 200) => new Response(JSON.stringify(data), {
      status,
      headers: { "content-type": "application/json; charset=utf-8", ...cors }
    });
    if (request.method === "OPTIONS") return new Response(null, { headers: cors });

    if (url.pathname === "/health" || url.pathname === "/v1/health") {
      return json({
        service: "iva-api",
        status: "online",
        model_backend: env.IVA_INFERENCE_URL ? "configured" : "not_configured"
      });
    }

    if (url.pathname === "/v1/models" && request.method === "GET") {
      return json({
        object: "list",
        data: [{ id: "iva-nano-40m", object: "model", owned_by: "iva" }]
      });
    }

    const callIVA = async (messages, options = {}) => {
      if (!env.IVA_INFERENCE_URL) throw new Error("IVA_INFERENCE_URL is not configured");
      const headers = { "content-type": "application/json" };
      if (env.IVA_BACKEND_TOKEN) headers.authorization = "Bearer " + env.IVA_BACKEND_TOKEN;
      const upstream = await fetch(env.IVA_INFERENCE_URL, {
        method: "POST",
        headers,
        body: JSON.stringify({
          messages,
          max_new_tokens: options.max_tokens ?? 160,
          temperature: options.temperature ?? 0.7,
          top_k: 40
        })
      });
      const data = await upstream.json().catch(() => ({}));
      if (!upstream.ok) throw new Error("IVA inference backend returned " + upstream.status);
      return data.text ?? data.choices?.[0]?.message?.content ?? "";
    };

    if (url.pathname === "/v1/chat/completions" && request.method === "POST") {
      const auth = request.headers.get("authorization") || "";
      if (!env.IVA_PUBLIC_API_KEY) return json({ error: { message: "API key is not configured" } }, 503);
      if (auth !== "Bearer " + env.IVA_PUBLIC_API_KEY) return json({ error: { message: "Unauthorized" } }, 401);
      let body;
      try { body = await request.json(); } catch { return json({ error: { message: "Invalid JSON" } }, 400); }
      if (!Array.isArray(body.messages) || !body.messages.length || body.messages.length > 12) {
        return json({ error: { message: "messages must contain 1 to 12 items" } }, 400);
      }
      const messages = body.messages.map(m => ({
        role: m?.role,
        content: typeof m?.content === "string" ? m.content : ""
      }));
      if (messages.some(m => !["user", "assistant"].includes(m.role) || !m.content.trim() || m.content.length > 4000)) {
        return json({ error: { message: "Each message must have role user/assistant and 1-4000 characters" } }, 400);
      }
      try {
        const answer = await callIVA(messages, body);
        return json({
          id: "chatcmpl-iva",
          object: "chat.completion",
          model: body.model || "iva-nano-40m",
          choices: [{ index: 0, message: { role: "assistant", content: answer }, finish_reason: "stop" }]
        });
      } catch (e) {
        return json({ error: { message: e.message } }, 503);
      }
    }

    if (url.pathname === "/telegram/webhook" && request.method === "POST") {
      if (!env.TELEGRAM_BOT_TOKEN || !env.TELEGRAM_WEBHOOK_SECRET) {
        return json({ error: "Telegram is not configured" }, 503);
      }
      if (request.headers.get("x-telegram-bot-api-secret-token") !== env.TELEGRAM_WEBHOOK_SECRET) {
        return json({ error: "Unauthorized" }, 401);
      }
      const update = await request.json().catch(() => null);
      const msg = update?.message;
      if (!msg?.chat?.id || !msg?.text) return json({ ok: true });
      try {
        const answer = await callIVA([{ role: "user", content: msg.text.slice(0, 4000) }]);
        await fetch("https://api.telegram.org/bot" + env.TELEGRAM_BOT_TOKEN + "/sendMessage", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            chat_id: msg.chat.id,
            text: answer || "IVA пока не смогла сформировать ответ."
          })
        });
        return json({ ok: true });
      } catch (e) {
        return json({ ok: false, error: e.message }, 503);
      }
    }

    return json({ error: { message: "Not found" } }, 404);
  }
};
