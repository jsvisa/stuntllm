module github.com/jsvisa/stuntllm/targets/openai-go

go 1.26.0

require (
	github.com/jsvisa/stuntllm/targets/lib/go v0.0.0
	github.com/openai/openai-go/v3 v3.111.0
)

require (
	github.com/coder/websocket v1.8.15 // indirect
	github.com/tidwall/gjson v1.20.6 // indirect
	github.com/tidwall/match v1.1.1 // indirect
	github.com/tidwall/pretty v1.3.0 // indirect
	github.com/tidwall/sjson v1.2.5 // indirect
)

replace github.com/jsvisa/stuntllm/targets/lib/go => ../lib/go
