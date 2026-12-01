import { ThinkingEffort } from "../types/enums.js";

export const NEXT_GEN_GEMINI_MIN_VERSION = 4000;

const THINKING_SUFFIXES: Array<{ suffix: string; level: ThinkingEffort }> = [
  { suffix: "extra-low", level: ThinkingEffort.Low },
  { suffix: "extra-high", level: ThinkingEffort.Xhigh },
  { suffix: "thinking", level: ThinkingEffort.High },
  { suffix: "minimal", level: ThinkingEffort.Minimal },
  { suffix: "medium", level: ThinkingEffort.Medium },
  { suffix: "high", level: ThinkingEffort.High },
  { suffix: "low", level: ThinkingEffort.Low },
];

const GEMINI_VERSION = /^gemini-(\d+)(?:\.(\d+))?/i;
const VERSIONED_FAMILY = /^gemini-(\d+)(?:\.(\d+))?-([a-z]+)$/i;
const COMPACT_GEMINI_ID = /^gemini(\d+(?:\.\d+)?)([a-z][a-z0-9]*)$/i;

export function parseThinkingSuffix(
  runtimeId: string,
): { baseId: string; level: ThinkingEffort } | undefined {
  const lower = runtimeId.toLowerCase();
  for (const { suffix, level } of THINKING_SUFFIXES) {
    if (lower.endsWith(`-${suffix}`)) {
      return { baseId: runtimeId.slice(0, -(suffix.length + 1)), level };
    }
  }
  return undefined;
}

export function geminiVersion(id: string): number {
  const match = GEMINI_VERSION.exec(id);
  if (!match) return 0;
  return Number(match[1]) * 1000 + Number(match[2] ?? 0);
}

export function isNextGenGemini(id: string): boolean {
  return geminiVersion(id) >= NEXT_GEN_GEMINI_MIN_VERSION;
}

export function parseVersionedFamily(
  publicId: string,
): { family: string; version: number } | undefined {
  const match = VERSIONED_FAMILY.exec(publicId);
  if (!match) return undefined;
  return {
    family: match[3].toLowerCase(),
    version: Number(match[1]) * 1000 + Number(match[2] ?? 0),
  };
}

export function expandCompactGeminiId(modelId: string): string | undefined {
  const match = COMPACT_GEMINI_ID.exec(modelId.trim());
  if (!match) return undefined;
  return `gemini-${match[1]}-${match[2].toLowerCase()}`;
}
