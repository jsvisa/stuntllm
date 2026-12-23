import OpenAI from "openai";

import { CALL, SCHEMA, TEXT, assert, key, run, url } from "../lib/cases.ts";

const client = new OpenAI({ baseURL: `${url}/v1`, apiKey: key, maxRetries: 0 });
const model = "gpt-4o";
const user = (content: string) => [{ role: "user" as const, content }];
const tool = { name: CALL.name, parameters: SCHEMA };

await run("openai", {
  openai_chat: {
    async text(prompt) {
      const answer = await client.chat.completions.create({ model, messages: user(prompt) });
      assert.equal(answer.choices[0].message.content, TEXT);
    },
    async stream(prompt) {
      let text = "";
      const chunks = await client.chat.completions.create({
        model,
        messages: user(prompt),
        stream: true,
      });
      for await (const chunk of chunks) text += chunk.choices[0]?.delta.content ?? "";
      assert.equal(text, TEXT);
    },
    async tool_call(prompt) {
      const answer = await client.chat.completions.create({
        model,
        messages: user(prompt),
        tools: [{ type: "function", function: tool }],
      });
      const call = answer.choices[0].message.tool_calls![0];
      assert(call.type === "function");
      assert.equal(call.function.name, CALL.name);
      assert.deepEqual(JSON.parse(call.function.arguments), CALL.input);
    },
    async usage(prompt) {
      const { usage } = await client.chat.completions.create({ model, messages: user(prompt) });
      assert.equal(usage!.prompt_tokens, 1000);
      assert.equal(usage!.completion_tokens, 200);
      assert.equal(usage!.prompt_tokens_details!.cached_tokens, 300);
    },
    async error(prompt) {
      await assert.rejects(
        client.chat.completions.create({ model, messages: user(prompt) }),
        OpenAI.RateLimitError,
      );
    },
  },
  openai_responses: {
    async text(input) {
      assert.equal((await client.responses.create({ model, input })).output_text, TEXT);
    },
    async stream(input) {
      let text = "";
      for await (const event of await client.responses.create({ model, input, stream: true })) {
        if (event.type === "response.output_text.delta") text += event.delta;
      }
      assert.equal(text, TEXT);
    },
    async tool_call(input) {
      const answer = await client.responses.create({
        model,
        input,
        tools: [{ type: "function", ...tool, strict: false }],
      });
      const call = answer.output.find((item) => item.type === "function_call")!;
      assert.equal(call.name, CALL.name);
      assert.deepEqual(JSON.parse(call.arguments), CALL.input);
    },
    async usage(input) {
      const { usage } = await client.responses.create({ model, input });
      assert.equal(usage!.input_tokens, 1000);
      assert.equal(usage!.output_tokens, 200);
      assert.equal(usage!.input_tokens_details.cached_tokens, 300);
    },
    async error(input) {
      await assert.rejects(client.responses.create({ model, input }), OpenAI.RateLimitError);
    },
  },
});
