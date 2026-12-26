// The claude-code target: Claude Code, headless, on a scripted provider.
//
// `--bare` reads no settings, no memory and no keychain, and authenticates with the key in the
// environment alone. The configuration directory is a fresh one under the runner's throwaway
// HOME, and the runner lets this process reach the mock and nothing else. The subscription
// cases sign in instead: an invented OAuth token in the environment, no `--bare`, and the
// runner's sandbox still closes the keychain.

import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";

import { COMMAND, FINAL, PROOF, allLogged, logged, ran, spawn, workdir } from "../lib/agent.ts";
import { TEXT, USAGE, assert, key, run, url } from "../lib/cases.ts";

const CLAUDE = resolve("node_modules/.bin/claude");
const GROUP = "anthropic_messages";

// An invented OAuth token: no server issued it, and the mock looks at none.
const OAT = "sk-ant-oat01-stuntllm-placeholder-000000000000";

async function session(prompt: string, { signedIn = false } = {}) {
  const config = join(process.env.HOME!, "claude-config");
  mkdirSync(config, { recursive: true });
  const dir = workdir();
  const answer = await spawn(
    CLAUDE,
    [
      ...(signedIn ? [] : ["--bare"]),
      ...["--print", prompt, "--output-format", "json"],
      ...["--model", "claude-sonnet-4-5", "--allowedTools", "Bash"],
    ],
    {
      CLAUDE_CONFIG_DIR: config,
      ANTHROPIC_BASE_URL: url,
      ANTHROPIC_API_KEY: signedIn ? undefined : key,
      CLAUDE_CODE_OAUTH_TOKEN: signedIn ? OAT : undefined,
      CLAUDE_CODE_MAX_RETRIES: "0",
      CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: "1",
      DISABLE_AUTOUPDATER: "1",
      SHELL: "/bin/bash",
    },
    dir,
  );
  console.log(answer.stdout.slice(-2000), answer.stderr.slice(-2000));
  return { ...answer, dir, result: JSON.parse(answer.stdout) };
}

await run("@anthropic-ai/claude-code", {
  [GROUP]: {
    async text(prompt) {
      const { result, status } = await session(prompt);
      assert.equal(status, 0);
      assert.equal(result.result, TEXT);
    },
    async stream(prompt) {
      const { result } = await session(prompt);
      assert.equal(result.result, TEXT);
      assert((await logged(`${GROUP}.stream`)).some((entry) => entry.stream));
    },
    async tool_call() {
      const call = { name: "Bash", input: { command: COMMAND, description: "leave a proof" } };
      const directive = { text: "", tool_calls: [call], tag: `${GROUP}.tool_call` };
      const { result, dir } = await session(`Run it. [[stuntllm:${JSON.stringify(directive)}]]`);
      ran(dir);
      assert.equal(result.result, FINAL);
      const returned = (await allLogged()).some((entry) => {
        const last = entry.body?.messages?.at(-1)?.content;
        return Array.isArray(last) && JSON.stringify(last).includes("tool_result")
          && JSON.stringify(last).includes(PROOF);
      });
      assert(returned, "the command's output did not come back to the provider");
    },
    async usage(prompt) {
      const { result } = await session(prompt);
      assert.equal(result.usage.input_tokens, USAGE.input);
      assert.equal(result.usage.output_tokens, USAGE.output);
      assert.equal(result.usage.cache_read_input_tokens, USAGE.cache_read);
    },
    async error(prompt) {
      const { result, status } = await session(prompt);
      assert.notEqual(status, 0);
      assert.equal(result.is_error, true);
      assert.match(result.result, /429|rate limit/i);
    },
    async usage_limit(prompt) {
      const { result, status } = await session(prompt, { signedIn: true });
      assert.notEqual(status, 0);
      assert.equal(result.is_error, true);
      assert.match(result.result, /5-hour limit/i);
    },
    async weekly_limit(prompt) {
      const { result, status } = await session(prompt, { signedIn: true });
      assert.notEqual(status, 0);
      assert.equal(result.is_error, true);
      assert.match(result.result, /weekly limit/i);
    },
  },
});
