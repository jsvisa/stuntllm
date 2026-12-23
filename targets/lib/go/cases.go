// Package cases is what the Go targets share: how a case is scripted, run and written down.
package cases

import (
	"encoding/json"
	"fmt"
	"os"
	"runtime/debug"
	"strings"
	"time"
)

const (
	Key  = "stuntllm-placeholder"
	Text = "hello from stuntllm"
	Tool = "get_weather"
)

// URL is the mock's.
func URL() string { return os.Getenv("STUNTLLM_URL") }

var directives = map[string]string{
	"text":      `"text":"hello from stuntllm"`,
	"stream":    `"text":"hello from stuntllm"`,
	"tool_call": `"text":"","tool_calls":[{"name":"get_weather","input":{"city":"Paris"}}]`,
	"usage":     `"input":1000,"output":200,"cache_read":300`,
	"error":     `"fault":"429"`,
}

var names = []string{"text", "stream", "tool_call", "usage", "error"}

// Body is one case: it sends the prompt and returns what did not hold, or nil.
type Body func(prompt string) error

// Equal says what differs, or nil.
func Equal[T comparable](got, want T) error {
	if got != want {
		return fmt.Errorf("%v was expected, got %v", want, got)
	}
	return nil
}

// Paris checks a tool call's arguments.
func Paris(arguments []byte) error {
	var input struct{ City string }
	if err := json.Unmarshal(arguments, &input); err != nil {
		return err
	}
	return Equal(input.City, "Paris")
}

// Run runs every case of one group and writes them down, with the version of `module`.
func Run(module, group string, bodies map[string]Body) {
	type result struct {
		Group    string  `json:"group"`
		Name     string  `json:"name"`
		Outcome  string  `json:"outcome"`
		Message  string  `json:"message,omitempty"`
		Duration float64 `json:"duration"`
	}
	var results []result
	failed := false
	for _, name := range names {
		prompt := fmt.Sprintf(`What is the weather in Paris? [[stuntllm:{%s,"tag":"%s.%s"}]]`,
			directives[name], group, name)
		started := time.Now()
		one := result{Group: group, Name: name, Outcome: "passed"}
		if err := bodies[name](prompt); err != nil {
			one.Outcome, one.Message, failed = "failed", err.Error(), true
			fmt.Println(group, name, err)
		}
		one.Duration = time.Since(started).Seconds()
		results = append(results, one)
	}
	written, err := json.Marshal(map[string]any{"version": version(module), "cases": results})
	if err != nil {
		panic(err)
	}
	if err := os.WriteFile(os.Getenv("STUNTLLM_CASES"), written, 0o600); err != nil {
		panic(err)
	}
	if failed {
		os.Exit(1)
	}
}

func version(module string) string {
	info, ok := debug.ReadBuildInfo()
	if ok {
		for _, dependency := range info.Deps {
			if dependency.Path == module {
				return strings.TrimPrefix(dependency.Version, "v")
			}
		}
	}
	return "unknown"
}
