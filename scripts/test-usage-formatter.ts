import assert from "node:assert/strict";
import { findLockedModels } from "../src/models/locked.js";
import { formatModelsList, formatUsageSummary } from "../src/usage/usage.js";

console.log("Running usage formatter tests...");

const baseUsage = {
  projectId: "test",
  endpoint: "test",
  groups: [],
  models: [],
  fetchedAt: Date.now(),
};

// Regression fixture for #3501 error message
const message3501 =
  "/v1internal:retrieveUserQuotaSummary failed: You are currently configured to use a Google Cloud Project but lack a Gemini Code Assist license. Please contact your administrator to request a license. (#3501)";

const out = formatUsageSummary({
  ...baseUsage,
  quotaSummaryError: message3501,
});

assert.ok(
  out.includes("needs a paid subscription") || out.includes("free-tier can't use that endpoint"),
);

// Plan-gated models: the backend lists them as `<family>-disabled` placeholders with a reason.
const neonReason =
  "Available on paid Google AI Pro and Ultra plans. Not included with your current plan.";
const backendModels = {
  "gemini-4-neon-disabled": {
    displayName: "Gemini 4 Neon",
    disabled: true,
    tagTitle: "Paid Pro",
    tagDescription: neonReason,
  },
  "claude-opus-5-5-disabled": { displayName: "Claude Opus 5.5", disabled: true },
  "gemini-4-carbon-disabled": { displayName: "Gemini 4 Carbon", disabled: true },
  "gemini-4-carbon-high": { displayName: "Gemini 4 Carbon (High)" },
  "gemini-4-argon-disabled": { displayName: "Gemini 4 Argon", disabled: true },
  "gemini-4-argon-low": { displayName: "Gemini 4 Argon (Low)" },
  "claude-opus-4-6-thinking": { displayName: "Claude Opus 4.6 (Thinking)" },
  chat_20706: { displayName: "internal chat", disabled: true },
  "gemini-9-internal-disabled": { displayName: "Internal", disabled: true, isInternal: true },
};
const locked = findLockedModels(backendModels);
assert.deepEqual(
  locked.map((m) => m.modelId),
  ["claude-opus-5-5", "gemini-4-neon"],
  "only families with no enabled variant are locked",
);
assert.equal(locked.find((m) => m.modelId === "gemini-4-neon")?.displayName, "Gemini 4 Neon");
assert.equal(locked.find((m) => m.modelId === "gemini-4-neon")?.reason, `Paid Pro: ${neonReason}`);
assert.equal(locked.find((m) => m.modelId === "claude-opus-5-5")?.reason, undefined);
assert.deepEqual(findLockedModels({ "gemini-4-neon-low": { displayName: "Gemini 4 Neon (Low)" } }), []);
assert.equal(
  findLockedModels({ "x-disabled": { disabled: true, tagTitle: "A\u001b[31mB" } })[0]?.reason,
  "A [31mB",
  "control characters from the backend are stripped",
);

const listed = formatModelsList({
  ...baseUsage,
  models: [{ modelId: "gemini-4-carbon-high", displayName: "Gemini 4 Carbon (High)", recommended: true }],
  lockedModels: locked,
});
assert.ok(/gemini-4-carbon-high/.test(listed), "enabled models are still listed");
assert.ok(/not enabled for this account/.test(listed), "locked section is shown");
assert.ok(/gemini-4-neon\s+Gemini 4 Neon\s+Paid Pro: Available on paid Google AI Pro/.test(listed));
assert.ok(!/gemini-4-carbon-disabled/.test(listed), "working families are not shown as locked");
const lockedOnly = formatModelsList({ ...baseUsage, lockedModels: locked });
assert.ok(/No models returned\./.test(lockedOnly) && /gemini-4-neon/.test(lockedOnly));
assert.ok(!/not enabled for this account/.test(formatModelsList({ ...baseUsage, models: [{ modelId: "a" }] })));

const mixed = formatModelsList({
  ...baseUsage,
  lockedModels: [
    { modelId: "claude-opus-5-5", displayName: "Claude Opus 5.5", reason: "Paid Pro: locked" },
    { modelId: "gemini-4-neon", displayName: "Gemini 4 Neon", reason: "Paid Pro: locked", viaEnterprise: true },
  ],
});
const enterpriseSection = mixed.slice(
  mixed.indexOf("Offered through Gemini Enterprise"),
  mixed.indexOf("Listed by the backend"),
);
assert.ok(/gemini-4-neon/.test(enterpriseSection), "Enterprise Gemini family is offered, not locked");
assert.ok(!/Paid Pro/.test(enterpriseSection), "the consumer plan reason is not shown for Enterprise");
assert.ok(
  /claude-opus-5-5.*Paid Pro: locked/.test(mixed.slice(mixed.indexOf("Listed by the backend"))),
  "non-Gemini locked models keep their reason",
);

console.log("Usage formatter tests passed!");
