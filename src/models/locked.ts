import type { LockedModelRow, ModelInfoRaw } from "../types/types.js";
import { isRecord } from "../utils/util.js";

const DISABLED_SUFFIX = /-disabled$/i;
const MAX_LOCK_REASON_LENGTH = 200;
const ENTERPRISE_TIERS = [
  { suffix: "low", label: "Low" },
  { suffix: "medium", label: "Medium" },
  { suffix: "high", label: "High" },
] as const;

type LockedEntry = { family: string; info: Record<string, unknown> };

function lockReason(info: Record<string, unknown>): string | undefined {
  const parts = [info.tagTitle, info.tagDescription].filter(
    (part): part is string => typeof part === "string" && part.trim().length > 0,
  );
  if (parts.length === 0) return undefined;
  const [title, ...rest] = parts;
  const text = rest.length > 0 ? `${title}: ${rest.join(" ")}` : String(title);
  // eslint-disable-next-line no-control-regex
  return text.replace(/[\u0000-\u001f\u007f]/g, " ").slice(0, MAX_LOCK_REASON_LENGTH);
}

/**
 * Families the backend lists but disables for this account (for example plan-gated releases).
 * A `-disabled` placeholder only counts as locked when its family has no enabled variant,
 * because working families such as Gemini 4 Carbon also carry a placeholder.
 */
function lockedEntries(modelsObj: Record<string, unknown>): LockedEntry[] {
  const isPlaceholder = (id: string, info: Record<string, unknown>) =>
    info.disabled === true || DISABLED_SUFFIX.test(id);
  const entries = Object.entries(modelsObj).filter(
    (entry): entry is [string, Record<string, unknown>] =>
      isRecord(entry[1]) && !entry[1].isInternal && !/^(chat_|tab_)/i.test(entry[0]),
  );
  const enabledIds = entries.filter(([id, info]) => !isPlaceholder(id, info)).map(([id]) => id);

  const locked: LockedEntry[] = [];
  for (const [id, info] of entries) {
    if (!isPlaceholder(id, info)) continue;
    const family = id.replace(DISABLED_SUFFIX, "");
    if (enabledIds.some((enabled) => enabled === family || enabled.startsWith(`${family}-`))) {
      continue;
    }
    locked.push({ family, info });
  }
  return locked.sort((a, b) => a.family.localeCompare(b.family));
}

export function findLockedModels(modelsObj: Record<string, unknown>): LockedModelRow[] {
  return lockedEntries(modelsObj).map(({ family, info }) => ({
    modelId: family,
    displayName: typeof info.displayName === "string" ? info.displayName : undefined,
    reason: lockReason(info),
  }));
}

/**
 * Gemini Enterprise has no model-list endpoint, and the consumer catalog marks a new Gemini
 * family as a locked placeholder until the consumer plan includes it. In Enterprise mode that
 * placeholder is the signal that the family exists, so it is offered with the standard tiers and
 * sent to Gemini Enterprise, whose license decides. A rejection surfaces as the backend's error.
 */
export function enterpriseCandidateModels(
  modelsObj: Record<string, unknown>,
): Record<string, ModelInfoRaw> {
  const candidates: Record<string, ModelInfoRaw> = {};
  for (const { family, info } of lockedEntries(modelsObj)) {
    if (!/^gemini-/i.test(family)) continue;
    const baseName = typeof info.displayName === "string" ? info.displayName : undefined;
    for (const { suffix, label } of ENTERPRISE_TIERS) {
      candidates[`${family}-${suffix}`] = {
        displayName: baseName ? `${baseName} (${label})` : undefined,
        supportsThinking: info.supportsThinking,
        supportsImages: info.supportsImages,
        maxTokens: info.maxTokens,
        maxOutputTokens: info.maxOutputTokens,
        modelProvider: info.modelProvider,
        apiProvider: info.apiProvider,
        recommended: true,
      };
    }
  }
  return candidates;
}

/** Add ids to the recommended list, unless the backend sent none (then nothing is filtered). */
export function withRecommendedIds(sorts: unknown, ids: string[]): unknown {
  if (ids.length === 0 || !Array.isArray(sorts) || sorts.length === 0) return sorts;
  const existing: unknown[] = sorts;
  return [...existing, { displayName: "Gemini Enterprise", groups: [{ modelIds: ids }] }];
}
