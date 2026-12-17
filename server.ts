import "dotenv/config";
import express from "express";
import fs from "node:fs";
import path from "node:path";
import { GoogleGenAI, ThinkingLevel } from "@google/genai";

interface LookupRequestBody {
  query?: unknown;
}

interface GroundedSource {
  url: string;
  title?: string;
}

const PORT = Number(process.env.PORT || 3000);
const isProduction = process.env.NODE_ENV === "production";

function getAiClient(): GoogleGenAI | null {
  const apiKey = (process.env.GEMINI_API_KEY || process.env.API_KEY || "").trim();
  if (!apiKey || apiKey === "MY_GEMINI_API_KEY") {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: { "User-Agent": "aistudio-build" },
      timeout: 24000,
    },
  });
}

function isSafeHttpUrl(rawUrl: unknown): rawUrl is string {
  if (typeof rawUrl !== "string") return false;
  try {
    const parsed = new URL(rawUrl.trim());
    return parsed.protocol === "https:" || parsed.protocol === "http:";
  } catch {
    return false;
  }
}

function isFragranticaUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    return (
      parsed.hostname === "fragrantica.com" ||
      parsed.hostname.endsWith(".fragrantica.com")
    );
  } catch {
    return false;
  }
}

function extractJsonObject(rawText: string): Record<string, unknown> | null {
  const trimmed = rawText.trim();
  if (!trimmed) return null;
  const fencedMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fencedMatch ? fencedMatch[1].trim() : trimmed;
  try {
    const parsed = JSON.parse(candidate);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch {
    // Fall through to regex extraction inside try/catch
  }
  const objectMatch = candidate.match(/\{[\s\S]*\}/);
  if (objectMatch) {
    try {
      const sliced = JSON.parse(objectMatch[0]);
      if (sliced && typeof sliced === "object" && !Array.isArray(sliced)) {
        return sliced as Record<string, unknown>;
      }
    } catch {
      return null;
    }
  }
  return null;
}

function normalizeNoteList(val: unknown): string[] {
  if (!Array.isArray(val)) return [];
  return val
    .map((item) => (typeof item === "string" ? item.trim() : ""))
    .filter((item) => item.length > 0)
    .slice(0, 18);
}

async function createApp() {
  const app = express();
  app.use(express.json({ limit: "64kb" }));

  app.post("/api/fragrantica-lookup", async (req, res) => {
    const body = (req.body || {}) as LookupRequestBody;
    const rawQuery = typeof body.query === "string" ? body.query.trim() : "";
    const cleanQuery = rawQuery.replace(/[\u0000-\u001f\u007f]/g, " ").trim();

    if (cleanQuery.length < 2 || cleanQuery.length > 120) {
      res.status(400).json({
        error: "Please enter a fragrance name between 2 and 120 characters.",
      });
      return;
    }

    const ai = getAiClient();
    if (!ai) {
      res.status(503).json({
        error:
          "Gemini API key is missing. Add GEMINI_API_KEY in Settings > Secrets to enable live Fragrantica lookups.",
      });
      return;
    }

    const systemInstruction = [
      "You are an expert fragrance researcher.",
      "CRITICAL GROUNDING RULES:",
      "1. Use Google Search to look up the user's exact fragrance on site:fragrantica.com.",
      "2. Extract ONLY the real, explicitly listed Brand/House, Fragrance Name, Gender, Top Notes, Heart (Middle) Notes, and Base Notes from Fragrantica.",
      "3. NEVER invent, guess, or fabricate notes. If no matching fragrance is found on Fragrantica or notes cannot be verified, return strictly: {\"notFound\": true}.",
      "4. If Fragrantica lists a single flat notes list without Top/Heart/Base tiers, place those verified notes in heartNotes and leave topNotes and baseNotes as [].",
      "5. Respond strictly as raw JSON (no extra commentary) matching:",
      '{"notFound": false, "name": string, "brand": string, "gender": "Men"|"Women"|"Unisex", "topNotes": string[], "heartNotes": string[], "baseNotes": string[], "sourceUrl": string}',
    ].join("\n");

    const userPrompt = `Look up "${cleanQuery}" on fragrantica.com using Google Search and return its real Brand/House, Name, Gender, Top Notes, Heart Notes, Base Notes, and Fragrantica URL as JSON.`;

    const ac = new AbortController();
    const timeoutMs = 12000;
    let timedOut = false;
    const timeoutId = setTimeout(() => {
      timedOut = true;
      ac.abort();
    }, timeoutMs);

    const onClientClose = () => {
      if (!res.writableEnded) {
        ac.abort();
      }
    };
    res.on("close", onClientClose);

    try {
      const primaryResponse = await Promise.race([
        ai.models.generateContent({
          model: "gemini-4-hydrogen",
          contents: userPrompt,
          config: {
            systemInstruction,
            tools: [{ googleSearch: {} }],
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            abortSignal: ac.signal,
            httpOptions: {
              timeout: timeoutMs,
              retryOptions: { attempts: 1 },
            },
          },
        }),
        new Promise<never>((_, reject) => {
          ac.signal.addEventListener(
            "abort",
            () => reject(new Error(timedOut ? "REQUEST_TIMEOUT" : "CLIENT_ABORTED")),
            { once: true }
          );
        }),
      ]);

      if (res.headersSent || res.writableEnded) return;

      // Extract grounded citation URLs from groundingMetadata
      const sourcesMap = new Map<string, GroundedSource>();
      const chunks =
        primaryResponse.candidates?.[0]?.groundingMetadata?.groundingChunks ?? [];
      for (const chunk of chunks) {
        const uri = chunk?.web?.uri;
        if (isSafeHttpUrl(uri) && !sourcesMap.has(uri)) {
          sourcesMap.set(uri, {
            url: uri,
            title: typeof chunk.web?.title === "string" ? chunk.web.title : undefined,
          });
        }
      }

      const sources = Array.from(sourcesMap.values());
      const fragranticaCitation = sources.find((s) => isFragranticaUrl(s.url));

      const rawOutput = primaryResponse.text ?? "";
      const parsed = extractJsonObject(rawOutput);
      if (!parsed) {
        throw new Error("PRIMARY_PARSE_FAILED");
      }

      const topNotes = normalizeNoteList(parsed.topNotes);
      const heartNotes = normalizeNoteList(parsed.heartNotes);
      const baseNotes = normalizeNoteList(parsed.baseNotes);
      const totalNotes = topNotes.length + heartNotes.length + baseNotes.length;
      const isNotFound = parsed.notFound === true || parsed.found === false || totalNotes === 0;

      if (isNotFound) {
        throw new Error("PRIMARY_NOT_FOUND");
      }

      const candidateUrl = isSafeHttpUrl(parsed.sourceUrl)
        ? parsed.sourceUrl.trim()
        : isSafeHttpUrl(parsed.fragranticaUrl)
        ? parsed.fragranticaUrl.trim()
        : "";
      const verifiedSourceUrl =
        (fragranticaCitation ? fragranticaCitation.url : "") ||
        (candidateUrl && isFragranticaUrl(candidateUrl) ? candidateUrl : "") ||
        (candidateUrl || (sources[0] ? sources[0].url : ""));

      const rawGender =
        typeof parsed.gender === "string" ? parsed.gender.trim() : "Unisex";
      const gender: "Men" | "Women" | "Unisex" =
        rawGender === "Men" || rawGender === "Women" || rawGender === "Unisex"
          ? rawGender
          : "Unisex";

      const name =
        typeof parsed.name === "string" && parsed.name.trim()
          ? parsed.name.trim()
          : cleanQuery;
      const brand =
        typeof parsed.brand === "string" && parsed.brand.trim()
          ? parsed.brand.trim()
          : typeof parsed.house === "string" && parsed.house.trim()
          ? parsed.house.trim()
          : "Fragrantica Verified";

      res.json({
        notFound: false,
        name,
        brand,
        gender,
        topNotes,
        heartNotes,
        baseNotes,
        sourceUrl: verifiedSourceUrl || null,
        source: "live",
        sources: sources.filter((s) => isFragranticaUrl(s.url)).slice(0, 4),
      });
    } catch (err: unknown) {
      if (res.headersSent || res.writableEnded) return;
      clearTimeout(timeoutId);

      const errMsg = err instanceof Error ? err.message : String(err);
      if (errMsg === "CLIENT_ABORTED") {
        return;
      }

      // Fallback to standard generateContent (without googleSearch) if search fails (429 / RESOURCE_EXHAUSTED / timeout / any error)
      const fallbackAc = new AbortController();
      let fallbackTimedOut = false;
      const fallbackTimer = setTimeout(() => {
        fallbackTimedOut = true;
        fallbackAc.abort();
      }, 16000);
      const onClientCloseFallback = () => {
        if (!res.writableEnded) {
          fallbackAc.abort();
        }
      };
      res.on("close", onClientCloseFallback);

      try {
        const fallbackInstruction = [
          "You are an expert fragrance researcher with deep knowledge of the Fragrantica database.",
          "Return the known Fragrantica note pyramid (Brand/House, Fragrance Name, Gender, Top Notes, Heart Notes, Base Notes) for the requested fragrance.",
          "If the fragrance is completely unknown or cannot be identified reliably, set notFound to true.",
          "Always set sourceUrl to null.",
        ].join("\n");

        const fallbackSchema = {
          type: "object",
          properties: {
            notFound: { type: "boolean" },
            name: { type: "string" },
            brand: { type: "string" },
            gender: { type: "string", enum: ["Men", "Women", "Unisex"] },
            topNotes: { type: "array", items: { type: "string" } },
            heartNotes: { type: "array", items: { type: "string" } },
            baseNotes: { type: "array", items: { type: "string" } },
            sourceUrl: { type: "string", nullable: true },
          },
          required: ["notFound", "name", "brand", "gender", "topNotes", "heartNotes", "baseNotes", "sourceUrl"],
        };

        const runFallbackModel = (modelName: "gemini-3.5-flash-lite" | "gemini-4-hydrogen") =>
          Promise.race([
            ai.models.generateContent({
              model: modelName,
              contents: `Provide the known Fragrantica Top, Heart (Middle), and Base notes for "${cleanQuery}" as JSON with sourceUrl set to null.`,
              config: {
                systemInstruction: fallbackInstruction,
                responseMimeType: "application/json",
                responseJsonSchema: fallbackSchema,
                ...(modelName === "gemini-4-hydrogen"
                  ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } }
                  : {}),
                abortSignal: fallbackAc.signal,
                httpOptions: {
                  timeout: 11000,
                  retryOptions: { attempts: modelName === "gemini-3.5-flash-lite" ? 2 : 1 },
                },
              },
            }),
            new Promise<never>((_, reject) => {
              fallbackAc.signal.addEventListener(
                "abort",
                () => reject(new Error(fallbackTimedOut ? "REQUEST_TIMEOUT" : "CLIENT_ABORTED")),
                { once: true }
              );
            }),
          ]);

        let fallbackResponse;
        try {
          fallbackResponse = await runFallbackModel("gemini-3.5-flash-lite");
        } catch (liteErr: unknown) {
          const liteMsg = liteErr instanceof Error ? liteErr.message : String(liteErr);
          if (liteMsg === "CLIENT_ABORTED" || fallbackTimedOut) {
            throw liteErr;
          }
          fallbackResponse = await runFallbackModel("gemini-4-hydrogen");
        }

        if (res.headersSent || res.writableEnded) return;

        const parsedFallback = extractJsonObject(fallbackResponse.text ?? "");
        if (!parsedFallback) {
          res.status(502).json({
            error: "Could not parse Fragrantica note data from fallback response. Please try again.",
          });
          return;
        }

        const topNotes = normalizeNoteList(parsedFallback.topNotes);
        const heartNotes = normalizeNoteList(parsedFallback.heartNotes);
        const baseNotes = normalizeNoteList(parsedFallback.baseNotes);
        const totalNotes = topNotes.length + heartNotes.length + baseNotes.length;
        const isNotFound =
          parsedFallback.notFound === true || parsedFallback.found === false || totalNotes === 0;

        if (isNotFound) {
          res.json({
            notFound: true,
            message: "Not found on Fragrantica -- try including the brand name.",
            sources: [],
          });
          return;
        }

        const rawGender =
          typeof parsedFallback.gender === "string" ? parsedFallback.gender.trim() : "Unisex";
        const gender: "Men" | "Women" | "Unisex" =
          rawGender === "Men" || rawGender === "Women" || rawGender === "Unisex"
            ? rawGender
            : "Unisex";

        const name =
          typeof parsedFallback.name === "string" && parsedFallback.name.trim()
            ? parsedFallback.name.trim()
            : cleanQuery;
        const brand =
          typeof parsedFallback.brand === "string" && parsedFallback.brand.trim()
            ? parsedFallback.brand.trim()
            : typeof parsedFallback.house === "string" && parsedFallback.house.trim()
            ? parsedFallback.house.trim()
            : "Fragrantica Knowledge";

        res.json({
          notFound: false,
          name,
          brand,
          gender,
          topNotes,
          heartNotes,
          baseNotes,
          sourceUrl: null,
          source: "ai",
          sources: [],
        });
        return;
      } catch (fallbackErr: unknown) {
        if (res.headersSent || res.writableEnded) return;
        const fbMsg = fallbackErr instanceof Error ? fallbackErr.message : String(fallbackErr);
        if (fbMsg === "CLIENT_ABORTED") {
          return;
        }

        if (fallbackTimedOut || fbMsg.includes("REQUEST_TIMEOUT") || fbMsg.includes("AbortError")) {
          res.status(504).json({
            error: "Fragrantica lookup timed out. Please retry.",
          });
          return;
        }
        if (
          fbMsg.includes("API_KEY_INVALID") ||
          fbMsg.includes("PERMISSION_DENIED") ||
          fbMsg.includes("401") ||
          fbMsg.includes("403")
        ) {
          res.status(403).json({
            error:
              "Gemini API key was rejected. Check GEMINI_API_KEY in Settings > Secrets.",
          });
          return;
        }
        if (
          fbMsg.includes("RESOURCE_EXHAUSTED") ||
          fbMsg.includes("RateLimitError") ||
          fbMsg.includes("429")
        ) {
          res.status(429).json({
            error:
              "Gemini quota or rate limit reached. Wait a moment and retry, or check billing/limits in Settings > Secrets.",
          });
          return;
        }
        res.status(502).json({
          error: "Unable to reach Fragrantica search right now. Please retry.",
        });
      } finally {
        clearTimeout(fallbackTimer);
        res.off("close", onClientCloseFallback);
      }
    } finally {
      clearTimeout(timeoutId);
      res.off("close", onClientClose);
    }
  });

  if (!isProduction) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        ws: false,
        hmr: false,
        watch: null,
      },
      appType: "custom",
    });
    app.use(vite.middlewares);
    app.get("*", (_req, res) => {
      const indexFile = path.resolve(process.cwd(), "index.html");
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send("index.html not found");
      }
    });
  } else {
    const distDir = path.resolve(process.cwd(), "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      const indexFile = path.join(distDir, "index.html");
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send("Build not found");
      }
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server listening on http://localhost:${PORT}`);
  });
}

createApp();
