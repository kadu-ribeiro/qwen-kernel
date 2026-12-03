# qk-server

Rust HTTP inference server for the qwen-kernel engine.

## Build

```bash
cargo build --release
```

The binary is `target/release/qk-server`.

## Run

```bash
qk-server --model /path/model.gguf \
  --engine-lib ../build/libqk.so \
  --host 0.0.0.0 \
  --port 8090 \
  --slots 8 \
  --ctx 1024 \
  --chunk 8 \
  --queue 64
```

`--engine-lib` can also be supplied as `QK_ENGINE_LIB`.

The server reads tokenizer metadata and the chat template from the GGUF file.
Tensor data is handled only by the engine library.

## Endpoints

- `GET /health`
- `GET /props`
- `GET /v1/models`
- `POST /tokenize`
- `POST /detokenize`
- `POST /completion`
- `POST /completions`
- `POST /v1/completions`
- `POST /v1/chat/completions`
- `POST /v1/messages` (Anthropic Messages API)
- `POST /v1/messages/count_tokens`

All request bodies must use `Content-Type: application/json`. Error responses
use the llama.cpp-style JSON shape:

```json
{"error":{"code":400,"message":"...","type":"invalid_request_error"}}
```

### Anthropic Messages (`/v1/messages`)

Speaks enough of the Anthropic Messages API for the Claude CLI: `system`
(string or text blocks), `messages` with `text`/`tool_use`/`tool_result`
content blocks, `tools`, `stop_sequences`, assistant prefill, and SSE
streaming (`message_start` / `content_block_*` / `message_delta` /
`message_stop`). Requests are rendered into the Qwen3 ChatML format (tools as
a hermes-style `<tools>` system block, tool results as `<tool_response>`);
generated `<tool_call>` JSON blocks are parsed back into Anthropic `tool_use`
content blocks, and stray `<think>` blocks are dropped. Past `tool_use` blocks
re-render byte-identically to the emission format the `<tools>` preamble
demands (`{"name": ..., "arguments": ...}`, `json.dumps`-style spacing,
original argument-key order) so the model never sees a degraded shape to
imitate. Malformed generated `<tool_call>` blocks are recovered instead of
ending the turn: a missing `"name"` is inferred when the argument keys match
exactly one advertised tool, known JSON corruptions are repaired, and anything
still unusable triggers an internal retry — the server feeds the model a
synthetic error `<tool_response>` and lets it re-emit the call (up to 2
retries) before falling back to passing the raw block through as text. `stop_reason` maps to
`end_turn` / `max_tokens` / `stop_sequence` / `tool_use`. Errors from this
endpoint use the Anthropic error shape
(`{"type":"error","error":{"type":"...","message":"..."}}`). Image content is
rejected.

### OpenAI tool calling (`/v1/chat/completions`)

A chat request with a non-empty `tools` list, a `tool` message, assistant
`tool_calls` or null `content` runs on the `/v1/messages` machinery: leading
`system`/`developer` messages become the system prompt, consecutive `tool`
messages become one user turn of `<tool_response>` blocks, and assistant
`tool_calls` (`function.arguments` as a JSON string) re-render as `<tool_call>`
history. Generation, tool-call parsing, recovery and retry are shared.
Responses carry `message.tool_calls` (`id: "call_..."`, `type: "function"`,
`function.arguments` as a JSON string) with `finish_reason: "tool_calls"`;
reasoning is never returned. Streaming sends a `delta.role` chunk,
`delta.content` pieces, one `delta.tool_calls` chunk per call (whole arguments
at once), a final chunk with `finish_reason`, a `choices: []` usage chunk when
`stream_options.include_usage` is set, then `data: [DONE]`.
`tool_choice: "none"` renders without tools and returns any generated call as
text; `"required"` and named choices behave like `"auto"`;
`parallel_tool_calls: false` keeps only the first call. `max_completion_tokens`
wins over `max_tokens`, `stop` may be a string or a list, and unknown fields
are ignored. Requests without tools keep the plain chat behavior.

## Engine Library Contract

The engine library is loaded at startup with `dlopen` through `libloading`.
It must export the C ABI in `../include/qk.h`.

All engine calls are made from one dedicated OS thread. HTTP, JSON parsing,
tokenization, chat rendering, stop-string handling, and streaming text handling
remain in Rust before requests cross into the engine.

## Tests

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```

The build script compiles `../stub/qk_stub.c` into a shared library for tests,
so normal test runs do not need a GPU or model file.

The real Qwen tokenizer fixtures are gated by `QK_MODEL_GGUF`:

```bash
QK_MODEL_GGUF=/path/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf cargo test real_vocab
```
