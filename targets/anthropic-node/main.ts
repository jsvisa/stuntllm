import Anthropic from "@anthropic-ai/sdk";

import { CALL, SCHEMA, TEXT, assert, key, run, url } from "../lib/cases.ts";

const client = new Anthropic({ baseURL: url, apiKey: key, maxRetries: 0 });
const ask = (content: string) => ({
  model: "claude-sonnet-4-5",
  max_tokens: 256,
  messages: [{ role: "user" as const, content }],
});

await run("@anthropic-ai/sdk", {
  anthropic_messages: {
    async text(prompt) {
      const answer = await client.messages.create(ask(prompt));
      assert(answer.content[0].type === "text");
      assert.equal(answer.content[0].text, TEXT);
    },
    async stream(prompt) {
      const answer = await client.messages.stream(ask(prompt)).finalText();
      assert.equal(answer, TEXT);
    },
    async tool_call(prompt) {
      const answer = await client.messages.create({
        ...ask(prompt),
        tools: [{ name: CALL.name, input_schema: SCHEMA }],
      });
      const call = answer.content.find((block) => block.type === "tool_use")!;
      assert.equal(call.name, CALL.name);
      assert.deepEqual(call.input, CALL.input);
      assert.equal(answer.stop_reason, "tool_use");
    },
    async usage(prompt) {
      const { usage } = await client.messages.create(ask(prompt));
      assert.equal(usage.input_tokens, 1000);
      assert.equal(usage.output_tokens, 200);
      assert.equal(usage.cache_read_input_tokens, 300);
    },
    async error(prompt) {
      await assert.rejects(client.messages.create(ask(prompt)), Anthropic.RateLimitError);
    },
  },
});
