// The openai-go target: OpenAI's Go SDK against the mock.
package main

import (
	"context"
	"errors"
	"fmt"

	cases "github.com/jsvisa/stuntllm/targets/lib/go"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
)

func main() {
	ctx := context.Background()
	client := openai.NewClient(
		option.WithBaseURL(cases.URL()+"/v1"),
		option.WithAPIKey(cases.Key),
		option.WithMaxRetries(0),
	)
	params := func(prompt string) openai.ChatCompletionNewParams {
		return openai.ChatCompletionNewParams{
			Model:    "gpt-4o",
			Messages: []openai.ChatCompletionMessageParamUnion{openai.UserMessage(prompt)},
		}
	}
	answered := func(prompt string) (*openai.ChatCompletion, error) {
		return client.Chat.Completions.New(ctx, params(prompt))
	}
	cases.Run("github.com/openai/openai-go/v3", "openai_chat", map[string]cases.Body{
		"text": func(prompt string) error {
			answer, err := answered(prompt)
			if err != nil {
				return err
			}
			return cases.Equal(answer.Choices[0].Message.Content, cases.Text)
		},
		"stream": func(prompt string) error {
			stream := client.Chat.Completions.NewStreaming(ctx, params(prompt))
			text := ""
			for stream.Next() {
				if chunk := stream.Current(); len(chunk.Choices) > 0 {
					text += chunk.Choices[0].Delta.Content
				}
			}
			if err := stream.Err(); err != nil {
				return err
			}
			return cases.Equal(text, cases.Text)
		},
		"tool_call": func(prompt string) error {
			asked := params(prompt)
			asked.Tools = []openai.ChatCompletionToolUnionParam{
				openai.ChatCompletionFunctionTool(openai.FunctionDefinitionParam{Name: cases.Tool}),
			}
			answer, err := client.Chat.Completions.New(ctx, asked)
			if err != nil {
				return err
			}
			calls := answer.Choices[0].Message.ToolCalls
			if len(calls) != 1 {
				return fmt.Errorf("one tool call was expected, got %d", len(calls))
			}
			return errors.Join(
				cases.Equal(calls[0].Function.Name, cases.Tool),
				cases.Paris([]byte(calls[0].Function.Arguments)),
			)
		},
		"usage": func(prompt string) error {
			answer, err := answered(prompt)
			if err != nil {
				return err
			}
			return errors.Join(
				cases.Equal(answer.Usage.PromptTokens, 1000),
				cases.Equal(answer.Usage.CompletionTokens, 200),
				cases.Equal(answer.Usage.PromptTokensDetails.CachedTokens, 300),
			)
		},
		"error": func(prompt string) error {
			_, err := answered(prompt)
			var refused *openai.Error
			if !errors.As(err, &refused) {
				return fmt.Errorf("the SDK's *Error was expected, got %v", err)
			}
			return cases.Equal(refused.StatusCode, 429)
		},
	})
}
