import { createAnthropic } from "@ai-sdk/anthropic";
import { createOpenAI } from "@ai-sdk/openai";
import { APICallError, generateText, jsonSchema, streamText, tool, type LanguageModel } from "ai";

import { CALL, SCHEMA, TEXT, assert, key, run, url } from "../lib/cases.ts";

const openai = createOpenAI({ baseURL: `${url}/v1`, apiKey: key });
const anthropic = createAnthropic({ baseURL: `${url}/v1`, apiKey: key });
const tools = { [CALL.name]: tool({ inputSchema: jsonSchema(SCHEMA) }) };
const maxRetries = 0;

// `input` is the AI SDK's whole input: Anthropic's counts the cached part beside `input`.
const of = (model: LanguageModel, input: number) => ({
  async text(prompt: string) {
    assert.equal((await generateText({ model, prompt, maxRetries })).text, TEXT);
  },
  async stream(prompt: string) {
    let text = "";
    const answer = streamText({ model, prompt, maxRetries });
    for await (const piece of answer.textStream) text += piece;
    assert.equal(text, TEXT);
  },
  async tool_call(prompt: string) {
    const { toolCalls } = await generateText({ model, prompt, tools, maxRetries });
    assert.equal(toolCalls[0].toolName, CALL.name);
    assert.deepEqual(toolCalls[0].input, CALL.input);
  },
  async usage(prompt: string) {
    const { usage } = await generateText({ model, prompt, maxRetries });
    assert.equal(usage.inputTokens, input);
    assert.equal(usage.outputTokens, 200);
    assert.equal(usage.inputTokenDetails.cacheReadTokens, 300);
  },
  async error(prompt: string) {
    await assert.rejects(
      generateText({ model, prompt, maxRetries }),
      (error) => APICallError.isInstance(error) && error.statusCode === 429,
    );
  },
});

await run("ai", {
  openai_chat: of(openai.chat("gpt-4o"), 1000),
  openai_responses: of(openai.responses("gpt-4o"), 1000),
  anthropic_messages: of(anthropic("claude-sonnet-4-5"), 1300),
});
