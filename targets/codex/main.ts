// The codex target: Codex CLI, headless, on a scripted provider.
//
// CODEX_HOME is a fresh directory under the runner's throwaway HOME, holding only the
// configuration written here, and the runner lets this process reach the mock and nothing else.
// Codex's own sandbox is turned off: the runner's is around the whole process already. The
// subscription cases sign in instead: a written auth.json with invented tokens, and a config
// that asks for OpenAI auth.

import { mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

import { COMMAND, FINAL, PROOF, allLogged, logged, ran, spawn, workdir } from "../lib/agent.ts";
import { TEXT, USAGE, assert, key, run, url } from "../lib/cases.ts";

const CODEX = resolve("node_modules/.bin/codex");
const GROUP = "openai_responses";

const CONFIG = `model = "gpt-5-codex"
model_provider = "stuntllm"
web_search = "disabled"

[analytics]
enabled = false

[model_providers.stuntllm]
name = "stuntllm"
base_url = "${url}/v1"
env_key = "STUNTLLM_KEY"
wire_api = "responses"
request_max_retries = 0
stream_max_retries = 0
`;

const SIGNED_IN_CONFIG = `model = "gpt-5-codex"
model_provider = "stuntllm"
web_search = "disabled"

[analytics]
enabled = false

[model_providers.stuntllm]
name = "stuntllm"
base_url = "${url}/v1"
requires_openai_auth = true
wire_api = "responses"
request_max_retries = 0
stream_max_retries = 0
`;

/** The sign-in ChatGPT's plan gives Codex, built from invented values: nothing here was issued
 * by anyone, and the token is left unsigned on purpose. */
function auth(): string {
  const b64 = (value: object) => Buffer.from(JSON.stringify(value)).toString("base64url");
  const now = Math.floor(Date.now() / 1000);
  const claims = {
    email: "stuntllm@example.invalid",
    exp: now + 365 * 86400,
    "https://api.openai.com/auth": {
      chatgpt_plan_type: "plus",
      chatgpt_user_id: "user-stuntllm",
      chatgpt_account_id: "acc-stuntllm",
    },
  };
  return JSON.stringify({
    auth_mode: "chatgpt",
    OPENAI_API_KEY: null,
    tokens: {
      id_token: `${b64({ alg: "none" })}.${b64(claims)}.stuntllm`,
      access_token: "stuntllm-placeholder-access-token",
      refresh_token: "stuntllm-placeholder-refresh-token",
      account_id: "acc-stuntllm",
    },
    last_refresh: new Date().toISOString(),
  });
}

async function session(prompt: string, { signedIn = false } = {}) {
  const home = join(process.env.HOME!, "codex-home");
  mkdirSync(home, { recursive: true });
  writeFileSync(join(home, "config.toml"), signedIn ? SIGNED_IN_CONFIG : CONFIG);
  if (signedIn) writeFileSync(join(home, "auth.json"), auth());
  const dir = workdir();
  const answer = await spawn(
    CODEX,
    [
      "exec",
      "--json",
      "--skip-git-repo-check",
      "--dangerously-bypass-approvals-and-sandbox",
      prompt,
    ],
    signedIn
      ? {
          CODEX_HOME: home,
          SHELL: "/bin/bash",
          CODEX_REFRESH_TOKEN_URL_OVERRIDE: `${url}/oauth/token`,
          CODEX_REVOKE_TOKEN_URL_OVERRIDE: `${url}/oauth/revoke`,
        }
      : { CODEX_HOME: home, STUNTLLM_KEY: key, SHELL: "/bin/bash" },
    dir,
  );
  console.log(answer.stdout.slice(-2000), answer.stderr.slice(-2000));
  const events = answer.stdout
    .split("\n")
    .filter((line) => line.startsWith("{"))
    .map((line) => JSON.parse(line));
  const messages = events.filter((event) => event.item?.type === "agent_message");
  return {
    status: answer.status,
    dir,
    events,
    answer: messages.at(-1)?.item.text as string | undefined,
    usage: events.find((event) => event.type === "turn.completed")?.usage,
  };
}

await run("@openai/codex", {
  [GROUP]: {
    async text(prompt) {
      const { answer, status } = await session(prompt);
      assert.equal(status, 0);
      assert.equal(answer, TEXT);
    },
    async stream(prompt) {
      const { answer } = await session(prompt);
      assert.equal(answer, TEXT);
      assert((await logged(`${GROUP}.stream`)).some((entry) => entry.stream));
    },
    async tool_call() {
      const call = { name: "exec_command", input: { cmd: COMMAND } };
      const directive = { text: "", tool_calls: [call], tag: `${GROUP}.tool_call` };
      const { answer, dir } = await session(`Run it. [[stuntllm:${JSON.stringify(directive)}]]`);
      ran(dir);
      assert.equal(answer, FINAL);
      const returned = (await allLogged()).some((entry) => {
        const last = entry.body?.input?.at?.(-1);
        return last?.type === "function_call_output" && JSON.stringify(last).includes(PROOF);
      });
      assert(returned, "the command's output did not come back to the provider");
    },
    async usage(prompt) {
      const { usage } = await session(prompt);
      assert.equal(usage.input_tokens, USAGE.input);
      assert.equal(usage.output_tokens, USAGE.output);
      assert.equal(usage.cached_input_tokens, USAGE.cache_read);
    },
    async error(prompt) {
      const { events, status } = await session(prompt);
      assert.notEqual(status, 0);
      const failed = events.find((event) => event.type === "turn.failed");
      assert(failed, "no turn.failed event");
      assert.match(failed.error.message, /429|rate.?limit|too many requests/i);
    },
    async usage_limit(prompt) {
      const { events, status } = await session(prompt, { signedIn: true });
      assert.notEqual(status, 0);
      const failed = events.find((event) => event.type === "turn.failed");
      assert(failed, "no turn.failed event");
      assert.match(failed.error.message, /usage limit/i);
      assert.match(failed.error.message, /try again at/);
    },
    async usage_not_included(prompt) {
      const { events, status } = await session(prompt, { signedIn: true });
      assert.notEqual(status, 0);
      const failed = events.find((event) => event.type === "turn.failed");
      assert(failed, "no turn.failed event");
      assert.match(failed.error.message, /upgrade to Plus/i);
    },
  },
});
