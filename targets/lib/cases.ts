// What every Node target shares: how a case is scripted, run and written down.
//
// A case puts its directive in the prompt and tags it `GROUP.NAME`; the runner passes a case
// only when the mock's log holds a request with that tag.

import { strict as assert } from "node:assert";
import { writeFileSync } from "node:fs";

export { assert };

export const url = process.env.STUNTLLM_URL!;
export const key = "stuntllm-placeholder";

export const TEXT = "hello from stuntllm";
export const CALL = { name: "get_weather", input: { city: "Paris" } };
export const USAGE = { input: 1000, output: 200, cache_read: 300 };
export const SCHEMA = {
  type: "object" as const,
  properties: { city: { type: "string" as const } },
  required: ["city"],
};

const DIRECTIVES = {
  text: { text: TEXT },
  stream: { text: TEXT },
  tool_call: { text: "", tool_calls: [CALL] },
  usage: USAGE,
  error: { fault: "429" },
  usage_limit: { fault: "usage_limit" },
  weekly_limit: { fault: "usage_limit", window: "seven_day" },
  usage_not_included: { fault: "usage_not_included", plan: "free" },
};

export type Name = keyof typeof DIRECTIVES;

export function prompt(group: string, name: Name): string {
  const directive = { ...DIRECTIVES[name], tag: `${group}.${name}` };
  return `What is the weather in Paris? [[stuntllm:${JSON.stringify(directive)}]]`;
}

export type Cases = Record<string, Partial<Record<Name, (prompt: string) => Promise<void>>>>;

export async function run(pkg: string, groups: Cases): Promise<void> {
  const { version } = JSON.parse(
    (await import("node:fs")).readFileSync(`node_modules/${pkg}/package.json`, "utf8"),
  );
  const cases = [];
  for (const [group, named] of Object.entries(groups)) {
    for (const [name, body] of Object.entries(named)) {
      const started = performance.now();
      let message: string | undefined;
      try {
        await body(prompt(group, name as Name));
      } catch (error) {
        message = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
        console.error(group, name, error);
      }
      cases.push({
        group,
        name,
        outcome: message === undefined ? "passed" : "failed",
        message,
        duration: (performance.now() - started) / 1000,
      });
    }
  }
  writeFileSync(process.env.STUNTLLM_CASES!, JSON.stringify({ version, cases }));
  process.exitCode = cases.every((one) => one.outcome === "passed") ? 0 : 1;
}
