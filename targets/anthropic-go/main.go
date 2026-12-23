// The anthropic-go target: Anthropic's Go SDK against the mock.
package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	cases "github.com/jsvisa/stuntllm/targets/lib/go"
)

func main() {
	ctx := context.Background()
	client := anthropic.NewClient(
		option.WithBaseURL(cases.URL()),
		option.WithAPIKey(cases.Key),
		option.WithMaxRetries(0),
	)
	params := func(prompt string) anthropic.MessageNewParams {
		return anthropic.MessageNewParams{
			Model:     "claude-sonnet-4-5",
			MaxTokens: 256,
			Messages:  []anthropic.MessageParam{anthropic.NewUserMessage(anthropic.NewTextBlock(prompt))},
		}
	}
	answered := func(prompt string) (*anthropic.Message, error) {
		return client.Messages.New(ctx, params(prompt))
	}
	cases.Run("github.com/anthropics/anthropic-sdk-go", "anthropic_messages", map[string]cases.Body{
		"text": func(prompt string) error {
			answer, err := answered(prompt)
			if err != nil {
				return err
			}
			return cases.Equal(answer.Content[0].Text, cases.Text)
		},
		"stream": func(prompt string) error {
			stream := client.Messages.NewStreaming(ctx, params(prompt))
			message := anthropic.Message{}
			for stream.Next() {
				if err := message.Accumulate(stream.Current()); err != nil {
					return err
				}
			}
			if err := stream.Err(); err != nil {
				return err
			}
			return cases.Equal(message.Content[0].Text, cases.Text)
		},
		"tool_call": func(prompt string) error {
			asked := params(prompt)
			asked.Tools = []anthropic.ToolUnionParam{{OfTool: &anthropic.ToolParam{
				Name:        cases.Tool,
				InputSchema: anthropic.ToolInputSchemaParam{Properties: map[string]any{}},
			}}}
			answer, err := client.Messages.New(ctx, asked)
			if err != nil {
				return err
			}
			for _, block := range answer.Content {
				if block.Type == "tool_use" {
					return errors.Join(cases.Equal(block.Name, cases.Tool), cases.Paris(block.Input))
				}
			}
			return fmt.Errorf("no tool_use block in %d", len(answer.Content))
		},
		"usage": func(prompt string) error {
			answer, err := answered(prompt)
			if err != nil {
				return err
			}
			return errors.Join(
				cases.Equal(answer.Usage.InputTokens, 1000),
				cases.Equal(answer.Usage.OutputTokens, 200),
				cases.Equal(answer.Usage.CacheReadInputTokens, 300),
			)
		},
		"error": func(prompt string) error {
			_, err := answered(prompt)
			var refused *anthropic.Error
			if !errors.As(err, &refused) {
				return fmt.Errorf("the SDK's *Error was expected, got %v", err)
			}
			return cases.Equal(refused.StatusCode, 429)
		},
	})
}
