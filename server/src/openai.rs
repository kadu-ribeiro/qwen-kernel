use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_stream::stream;
use axum::Json;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::{Stream, StreamExt};
use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::anthropic::{
    AnthropicContent, AnthropicMessage, Block, Generated, MessagesReq, ParsedEvent, SystemField,
    ToolDef, ToolResultContent, TurnEvent, collect_turn, malformed_fallback, start_turn,
    stream_turn, tool_call_markup,
};
use crate::http::{AppState, FinishKind, parse_json, resolve_sampling};
use crate::{Result, ServerError};

#[derive(Deserialize)]
struct Probe {
    tools: Option<Value>,
    messages: Option<Vec<ProbeMessage>>,
}

#[derive(Deserialize)]
struct ProbeMessage {
    role: Option<String>,
    content: Option<IgnoredAny>,
    tool_calls: Option<Vec<IgnoredAny>>,
}

pub(crate) fn needs_tools(body: &[u8]) -> bool {
    let Ok(probe) = serde_json::from_slice::<Probe>(body) else {
        return false;
    };
    let tools = match probe.tools {
        None => false,
        Some(Value::Array(list)) => !list.is_empty(),
        Some(_) => true,
    };
    tools
        || probe.messages.unwrap_or_default().iter().any(|message| {
            message.role.as_deref() == Some("tool")
                || message.content.is_none()
                || message
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty())
        })
}

#[derive(Deserialize)]
struct ToolChatReq {
    messages: Vec<MessageIn>,
    tools: Option<Vec<ToolIn>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    n_predict: Option<u32>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    stop: Option<StopIn>,
    stream: Option<bool>,
    stream_options: Option<StreamOptionsIn>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopIn {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct StreamOptionsIn {
    include_usage: Option<bool>,
}

#[derive(Deserialize)]
struct MessageIn {
    role: String,
    content: Option<ContentIn>,
    tool_calls: Option<Vec<ToolCallIn>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ContentIn {
    Text(String),
    Parts(Vec<PartIn>),
}

#[derive(Deserialize)]
struct PartIn {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
}

#[derive(Deserialize)]
struct ToolCallIn {
    function: FunctionCallIn,
}

#[derive(Deserialize)]
struct FunctionCallIn {
    name: String,
    arguments: Option<Value>,
}

#[derive(Deserialize)]
struct ToolIn {
    #[serde(rename = "type")]
    kind: Option<String>,
    function: Option<FunctionIn>,
}

#[derive(Deserialize)]
struct FunctionIn {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
}

struct ToolChat {
    req: MessagesReq,
    seed: Option<u64>,
    include_usage: bool,
    calls: CallFilter,
}

#[derive(Clone, Copy)]
struct CallFilter {
    enabled: bool,
    parallel: bool,
    admitted: usize,
}

impl CallFilter {
    fn admit(&mut self, event: ParsedEvent) -> Option<ParsedEvent> {
        match event {
            ParsedEvent::ToolCall { name, input } if !self.enabled => {
                Some(ParsedEvent::Text(tool_call_markup(&name, &input)))
            }
            ParsedEvent::ToolCall { .. } if !self.parallel && self.admitted > 0 => None,
            ParsedEvent::ToolCall { name, input } => {
                self.admitted += 1;
                Some(ParsedEvent::ToolCall { name, input })
            }
            ParsedEvent::Malformed { raw, .. } => Some(ParsedEvent::Text(malformed_fallback(&raw))),
            text => Some(text),
        }
    }
}

fn convert(req: ToolChatReq) -> Result<ToolChat> {
    if req.messages.is_empty() {
        return Err(ServerError::bad_request("messages must not be empty"));
    }
    let enabled = req.tool_choice.as_ref().and_then(Value::as_str) != Some("none");
    let tools = if enabled {
        tool_defs(req.tools.unwrap_or_default())
    } else {
        Vec::new()
    };
    let mut system = Vec::new();
    let mut messages: Vec<AnthropicMessage> = Vec::new();
    let mut after_tool = false;
    for message in req.messages {
        let is_tool = message.role == "tool";
        let text = content_text(message.content)?;
        match message.role.as_str() {
            "system" | "developer" if messages.is_empty() => system.push(text),
            "system" | "developer" => messages.push(turn("system", AnthropicContent::Text(text))),
            "assistant" => {
                let mut blocks = Vec::new();
                if !text.is_empty() {
                    blocks.push(Block {
                        kind: "text".to_owned(),
                        text: Some(text),
                        ..Block::default()
                    });
                }
                for call in message.tool_calls.unwrap_or_default() {
                    blocks.push(Block {
                        kind: "tool_use".to_owned(),
                        name: Some(call.function.name),
                        input: Some(call_input(call.function.arguments)),
                        ..Block::default()
                    });
                }
                messages.push(turn("assistant", AnthropicContent::Blocks(blocks)));
            }
            "tool" => {
                let result = Block {
                    kind: "tool_result".to_owned(),
                    content: Some(ToolResultContent::Text(text)),
                    ..Block::default()
                };
                match messages.last_mut() {
                    Some(AnthropicMessage {
                        content: AnthropicContent::Blocks(blocks),
                        ..
                    }) if after_tool => blocks.push(result),
                    _ => messages.push(turn("user", AnthropicContent::Blocks(vec![result]))),
                }
            }
            role => messages.push(turn(role, AnthropicContent::Text(text))),
        }
        after_tool = is_tool;
    }
    let stop_sequences = match req.stop {
        None => Vec::new(),
        Some(StopIn::One(stop)) => vec![stop],
        Some(StopIn::Many(stops)) => stops,
    };
    Ok(ToolChat {
        req: MessagesReq {
            model: None,
            max_tokens: req
                .max_completion_tokens
                .or(req.max_tokens)
                .or(req.n_predict),
            stream: req.stream.unwrap_or(false),
            system: (!system.is_empty()).then(|| SystemField::Text(system.join("\n\n"))),
            messages,
            tools,
            stop_sequences,
            temperature: req.temperature,
            top_p: req.top_p,
        },
        seed: req.seed,
        include_usage: req
            .stream_options
            .and_then(|options| options.include_usage)
            .unwrap_or(false),
        calls: CallFilter {
            enabled,
            parallel: req.parallel_tool_calls.unwrap_or(true),
            admitted: 0,
        },
    })
}

fn turn(role: &str, content: AnthropicContent) -> AnthropicMessage {
    AnthropicMessage {
        role: role.to_owned(),
        content,
    }
}

fn tool_defs(tools: Vec<ToolIn>) -> Vec<ToolDef> {
    let mut defs = Vec::new();
    for tool in tools {
        match tool.function {
            Some(function) if tool.kind.as_deref().is_none_or(|kind| kind == "function") => {
                defs.push(ToolDef {
                    name: function.name,
                    description: function.description,
                    input_schema: function.parameters,
                });
            }
            _ => tracing::warn!("ignoring unsupported tool of type {:?}", tool.kind),
        }
    }
    defs
}

fn content_text(content: Option<ContentIn>) -> Result<String> {
    match content {
        None => Ok(String::new()),
        Some(ContentIn::Text(text)) => Ok(text),
        Some(ContentIn::Parts(parts)) => parts
            .into_iter()
            .map(|part| {
                if part.kind == "text" {
                    Ok(part.text.unwrap_or_default())
                } else {
                    Err(ServerError::bad_request(format!(
                        "unsupported content part type: {}",
                        part.kind
                    )))
                }
            })
            .collect(),
    }
}

fn call_input(arguments: Option<Value>) -> Value {
    match arguments {
        Some(Value::String(text)) if !text.trim().is_empty() => {
            serde_json::from_str(&text).unwrap_or(Value::String(text))
        }
        Some(Value::String(_)) | Some(Value::Null) | None => json!({}),
        Some(other) => other,
    }
}

pub(crate) async fn chat_completion(state: AppState, body: &[u8]) -> Result<Response> {
    let ToolChat {
        mut req,
        seed,
        include_usage,
        calls,
    } = convert(parse_json(body)?)?;
    let sampling = resolve_sampling(req.temperature, req.top_p, seed);
    let turn = start_turn(&state, &mut req, sampling)?;
    let meta = ChunkMeta::new(&state.model_alias);
    let prompt_tokens = turn.input_tokens();
    if req.stream {
        let chunks = chat_chunks(
            stream_turn(state, turn),
            meta,
            calls,
            include_usage,
            prompt_tokens,
        )
        .map(|data| Ok::<_, axum::Error>(Event::default().data(data)));
        return Ok(Sse::new(chunks)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response());
    }
    let generated = collect_turn(&state, turn).await?;
    Ok(Json(completion_body(&meta, generated, calls, prompt_tokens)).into_response())
}

struct ChunkMeta {
    id: String,
    created: u64,
    model: String,
}

impl ChunkMeta {
    fn new(model: &str) -> Self {
        Self {
            id: format!("chatcmpl-{}", Uuid::new_v4()),
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_secs()),
            model: model.to_owned(),
        }
    }
}

fn finish_reason(finish: FinishKind, tool_calls: usize) -> &'static str {
    if tool_calls > 0 {
        "tool_calls"
    } else if finish == FinishKind::Limit {
        "length"
    } else {
        "stop"
    }
}

fn usage(prompt_tokens: usize, completion_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens
    })
}

fn tool_call(name: &str, input: &Value) -> Value {
    json!({
        "id": format!("call_{}", Uuid::new_v4().simple()),
        "type": "function",
        "function": { "name": name, "arguments": input.to_string() }
    })
}

fn completion_body(
    meta: &ChunkMeta,
    generated: Generated,
    mut calls: CallFilter,
    prompt_tokens: usize,
) -> Value {
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    for event in generated.events {
        match calls.admit(event) {
            Some(ParsedEvent::Text(text)) => content.push_str(&text),
            Some(ParsedEvent::ToolCall { name, input }) => {
                tool_calls.push(tool_call(&name, &input))
            }
            _ => {}
        }
    }
    let content = content.trim();
    let mut message = json!({
        "role": "assistant",
        "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::from(content) },
    });
    if !tool_calls.is_empty() {
        message["tool_calls"] = Value::Array(tool_calls);
    }
    json!({
        "id": meta.id,
        "object": "chat.completion",
        "created": meta.created,
        "model": meta.model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason(generated.finish, calls.admitted)
        }],
        "usage": usage(prompt_tokens, generated.output_tokens)
    })
}

struct ChunkEmitter {
    calls: CallFilter,
    text_started: bool,
    pending_ws: String,
}

impl ChunkEmitter {
    fn delta(&mut self, event: ParsedEvent) -> Option<Value> {
        match self.calls.admit(event)? {
            ParsedEvent::ToolCall { name, input } => {
                self.pending_ws.clear();
                let mut call = tool_call(&name, &input);
                call["index"] = json!(self.calls.admitted - 1);
                Some(json!({ "tool_calls": [call] }))
            }
            ParsedEvent::Text(text) if text.trim().is_empty() => {
                self.pending_ws.push_str(&text);
                None
            }
            ParsedEvent::Text(text) => {
                let lead = std::mem::take(&mut self.pending_ws);
                let piece = if self.text_started {
                    lead + &text
                } else {
                    text.trim_start().to_owned()
                };
                self.text_started = true;
                Some(json!({ "content": piece }))
            }
            ParsedEvent::Malformed { .. } => None,
        }
    }
}

fn chunk(meta: &ChunkMeta, delta: Value, finish: Option<&str>) -> String {
    json!({
        "id": meta.id,
        "object": "chat.completion.chunk",
        "created": meta.created,
        "model": meta.model,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }]
    })
    .to_string()
}

fn chat_chunks(
    events: impl Stream<Item = TurnEvent>,
    meta: ChunkMeta,
    calls: CallFilter,
    include_usage: bool,
    prompt_tokens: usize,
) -> impl Stream<Item = String> {
    stream! {
        yield chunk(&meta, json!({ "role": "assistant" }), None);
        let mut emitter = ChunkEmitter { calls, text_started: false, pending_ws: String::new() };
        let mut events = std::pin::pin!(events);
        while let Some(event) = events.next().await {
            match event {
                TurnEvent::Parsed(parsed) => {
                    if let Some(delta) = emitter.delta(parsed) {
                        yield chunk(&meta, delta, None);
                    }
                }
                TurnEvent::Error(message) => {
                    yield json!({ "error": { "message": message, "type": "internal_error" } }).to_string();
                    return;
                }
                TurnEvent::Done { finish, output_tokens, .. } => {
                    yield chunk(&meta, json!({}), Some(finish_reason(finish, emitter.calls.admitted)));
                    if include_usage {
                        yield json!({
                            "id": meta.id,
                            "object": "chat.completion.chunk",
                            "created": meta.created,
                            "model": meta.model,
                            "choices": [],
                            "usage": usage(prompt_tokens, output_tokens)
                        })
                        .to_string();
                    }
                }
            }
        }
        yield "[DONE]".to_owned();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anthropic::{OutputParser, render_prompt};
    use crate::template::CUE_THINK;
    use crate::test_support::Harness;

    fn convert_json(body: Value) -> Result<ToolChat> {
        convert(serde_json::from_value(body).expect("request parses"))
    }

    fn render(body: Value) -> String {
        let chat = convert_json(body).expect("converts");
        render_prompt(&chat.req, CUE_THINK).expect("renders")
    }

    fn filter(enabled: bool, parallel: bool) -> CallFilter {
        CallFilter {
            enabled,
            parallel,
            admitted: 0,
        }
    }

    fn parse(output: &str) -> Vec<ParsedEvent> {
        let mut parser = OutputParser::new(&[]);
        let mut events = parser.push(output);
        events.extend(parser.finish());
        events
    }

    fn meta() -> ChunkMeta {
        ChunkMeta::new("qwen-test")
    }

    #[test]
    fn renders_like_the_equivalent_anthropic_request() {
        let openai = render(json!({
            "model": "qwen",
            "messages": [
                { "role": "system", "content": "Be brief." },
                { "role": "user", "content": [
                    { "type": "text", "text": "List " },
                    { "type": "text", "text": "files." }
                ]},
                { "role": "assistant", "content": null, "tool_calls": [
                    { "id": "call_1", "type": "function", "function": {
                        "name": "shell", "arguments": "{\"workdir\": \"/w\", \"command\": [\"ls\"]}"
                    }},
                    { "id": "call_2", "type": "function", "function": {
                        "name": "read", "arguments": "{\"path\": \"a.txt\"}"
                    }}
                ]},
                { "role": "tool", "tool_call_id": "call_1", "content": "a.txt" },
                { "role": "tool", "tool_call_id": "call_2", "content": [{ "type": "text", "text": "hello" }] },
                { "role": "user", "content": "thanks" }
            ],
            "tools": [{ "type": "function", "function": {
                "name": "shell",
                "description": "Run a command",
                "parameters": { "type": "object", "properties": { "command": { "type": "array" } } }
            }}],
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "reasoning_effort": "high",
            "user": "client-1",
            "metadata": { "k": "v" }
        }));
        let anthropic: MessagesReq = serde_json::from_value(json!({
            "system": "Be brief.",
            "tools": [{
                "name": "shell",
                "description": "Run a command",
                "input_schema": { "type": "object", "properties": { "command": { "type": "array" } } }
            }],
            "messages": [
                { "role": "user", "content": "List files." },
                { "role": "assistant", "content": [
                    { "type": "tool_use", "id": "t1", "name": "shell", "input": { "workdir": "/w", "command": ["ls"] } },
                    { "type": "tool_use", "id": "t2", "name": "read", "input": { "path": "a.txt" } }
                ]},
                { "role": "user", "content": [
                    { "type": "tool_result", "tool_use_id": "t1", "content": "a.txt" },
                    { "type": "tool_result", "tool_use_id": "t2", "content": "hello" }
                ]},
                { "role": "user", "content": "thanks" }
            ]
        }))
        .expect("anthropic request parses");
        assert_eq!(
            openai,
            render_prompt(&anthropic, CUE_THINK).expect("renders")
        );
        assert!(openai.contains(
            "<|im_start|>assistant\n<tool_call>\n\
             {\"name\": \"shell\", \"arguments\": {\"workdir\": \"/w\", \"command\": [\"ls\"]}}\n\
             </tool_call>\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a.txt\"}}\n\
             </tool_call><|im_end|>\n"
        ));
        assert!(openai.contains(
            "<|im_start|>user\n<tool_response>\na.txt\n</tool_response>\n\
             <tool_response>\nhello\n</tool_response><|im_end|>\n<|im_start|>user\nthanks<|im_end|>\n"
        ));
    }

    #[test]
    fn hoists_leading_system_and_developer_messages() {
        let prompt = render(json!({
            "messages": [
                { "role": "developer", "content": "Rules." },
                { "role": "system", "content": "More rules." },
                { "role": "user", "content": "hi" },
                { "role": "system", "content": "Reminder." },
                { "role": "assistant", "content": "Done.", "tool_calls": null },
                { "role": "user", "content": "next" }
            ],
            "tools": [{ "type": "function", "function": { "name": "shell" } }]
        }));
        assert!(prompt.starts_with("<|im_start|>system\nRules.\n\nMore rules.\n\n# Tools"));
        assert!(prompt.contains(
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>system\nReminder.<|im_end|>\n\
             <|im_start|>assistant\nDone.<|im_end|>\n"
        ));
    }

    #[test]
    fn maps_sampling_limits_and_tool_choice() {
        let chat = convert_json(json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [
                { "type": "function", "function": { "name": "shell", "parameters": {} } },
                { "type": "custom", "name": "apply_patch" }
            ],
            "tool_choice": { "type": "function", "function": { "name": "shell" } },
            "max_tokens": 64,
            "max_completion_tokens": 32,
            "stop": "END",
            "stream": true,
            "stream_options": { "include_usage": true },
            "temperature": 0.5,
            "top_p": 0.9,
            "seed": 7
        }))
        .expect("converts");
        assert_eq!(chat.req.tools.len(), 1);
        assert_eq!(chat.req.tools[0].name, "shell");
        assert!(chat.calls.enabled && chat.calls.parallel);
        assert_eq!(chat.req.max_tokens, Some(32));
        assert_eq!(chat.req.stop_sequences, vec!["END".to_owned()]);
        assert!(chat.req.stream && chat.include_usage);
        assert_eq!(
            (chat.req.temperature, chat.req.top_p, chat.seed),
            (Some(0.5), Some(0.9), Some(7))
        );

        let none = convert_json(json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [{ "type": "function", "function": { "name": "shell" } }],
            "tool_choice": "none",
            "parallel_tool_calls": false,
            "max_tokens": 64,
            "stop": ["a", "b"],
            "stream": null,
            "stream_options": null
        }))
        .expect("converts");
        assert!(none.req.tools.is_empty());
        assert!(!none.calls.enabled && !none.calls.parallel);
        assert_eq!(none.req.max_tokens, Some(64));
        assert_eq!(
            none.req.stop_sequences,
            vec!["a".to_owned(), "b".to_owned()]
        );
        assert!(!none.req.stream && !none.include_usage);
    }

    #[test]
    fn accepts_object_and_empty_arguments() {
        let prompt = render(json!({
            "messages": [
                { "role": "user", "content": "go" },
                { "role": "assistant", "tool_calls": [
                    { "type": "function", "function": { "name": "a", "arguments": { "x": 1 } } },
                    { "type": "function", "function": { "name": "b", "arguments": "" } },
                    { "type": "function", "function": { "name": "c" } }
                ]},
                { "role": "tool", "content": null }
            ]
        }));
        assert!(prompt.contains("{\"name\": \"a\", \"arguments\": {\"x\": 1}}"));
        assert!(prompt.contains("{\"name\": \"b\", \"arguments\": {}}"));
        assert!(prompt.contains("{\"name\": \"c\", \"arguments\": {}}"));
        assert!(
            prompt.contains("<|im_start|>user\n<tool_response>\n\n</tool_response><|im_end|>\n")
        );
    }

    #[test]
    fn rejects_images_and_empty_messages() {
        let image = convert_json(json!({
            "messages": [{ "role": "user", "content": [
                { "type": "image_url", "image_url": { "url": "data:," } }
            ]}],
            "tools": [{ "type": "function", "function": { "name": "shell" } }]
        }));
        assert!(matches!(image, Err(ServerError::BadRequest(_))));
        let empty = convert_json(json!({ "messages": [] }));
        assert!(matches!(empty, Err(ServerError::BadRequest(_))));
    }

    #[test]
    fn routes_only_requests_that_need_tool_handling() {
        let route = |body: Value| needs_tools(body.to_string().as_bytes());
        let user = json!({ "role": "user", "content": "hi" });
        assert!(!route(json!({ "messages": [user] })));
        assert!(!route(json!({ "messages": [user], "tools": [] })));
        assert!(!route(json!({ "messages": [user], "tools": null })));
        assert!(!route(
            json!({ "messages": [user, { "role": "assistant", "content": "x", "tool_calls": [] }] })
        ));
        assert!(route(
            json!({ "messages": [user], "tools": [{ "type": "function" }] })
        ));
        assert!(route(
            json!({ "messages": [user, { "role": "tool", "content": "x" }] })
        ));
        assert!(route(
            json!({ "messages": [user, { "role": "assistant", "content": null }] })
        ));
        assert!(route(
            json!({ "messages": [user, { "role": "assistant", "content": "x", "tool_calls": [{}] }] })
        ));
        assert!(!needs_tools(b"{"));
    }

    #[test]
    fn response_body_reports_tool_calls() {
        let events = parse(
            "I will check.\n<tool_call>\n{\"name\": \"shell\", \"arguments\": {\"command\": [\"ls\", \"-a\"], \"workdir\": \"/w\"}}\n</tool_call>\n",
        );
        let generated = Generated {
            events,
            finish: FinishKind::Eos,
            stopping_word: String::new(),
            output_tokens: 21,
        };
        let body = completion_body(&meta(), generated, filter(true, true), 100);
        assert_eq!(body["object"], "chat.completion");
        assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
        assert!(body["created"].as_u64().unwrap() > 0);
        assert_eq!(body["model"], "qwen-test");
        let choice = &body["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["role"], "assistant");
        assert_eq!(choice["message"]["content"], "I will check.");
        let call = &choice["message"]["tool_calls"][0];
        assert!(call["id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["name"], "shell");
        assert_eq!(
            call["function"]["arguments"],
            "{\"command\":[\"ls\",\"-a\"],\"workdir\":\"/w\"}"
        );
        assert_eq!(
            body["usage"],
            json!({ "prompt_tokens": 100, "completion_tokens": 21, "total_tokens": 121 })
        );
    }

    #[test]
    fn response_body_without_calls_uses_stop_or_length() {
        let only_call = Generated {
            events: parse("<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>"),
            finish: FinishKind::Eos,
            stopping_word: String::new(),
            output_tokens: 3,
        };
        let body = completion_body(&meta(), only_call, filter(true, true), 1);
        assert_eq!(body["choices"][0]["message"]["content"], Value::Null);

        let text = |finish| Generated {
            events: parse("  Hello there.\n"),
            finish,
            stopping_word: String::new(),
            output_tokens: 3,
        };
        let stop = completion_body(&meta(), text(FinishKind::Eos), filter(true, true), 1);
        assert_eq!(stop["choices"][0]["finish_reason"], "stop");
        assert_eq!(stop["choices"][0]["message"]["content"], "Hello there.");
        assert!(stop["choices"][0]["message"].get("tool_calls").is_none());
        let length = completion_body(&meta(), text(FinishKind::Limit), filter(true, true), 1);
        assert_eq!(length["choices"][0]["finish_reason"], "length");
        let word = completion_body(&meta(), text(FinishKind::Word), filter(true, true), 1);
        assert_eq!(word["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn call_filter_honors_tool_choice_none_and_serial_calls() {
        let output = "<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>\n<tool_call>{\"name\": \"b\", \"arguments\": {}}</tool_call>";
        let generated = || Generated {
            events: parse(output),
            finish: FinishKind::Eos,
            stopping_word: String::new(),
            output_tokens: 9,
        };
        let serial = completion_body(&meta(), generated(), filter(true, false), 1);
        let calls = serial["choices"][0]["message"]["tool_calls"]
            .as_array()
            .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "a");

        let none = completion_body(&meta(), generated(), filter(false, true), 1);
        assert_eq!(none["choices"][0]["finish_reason"], "stop");
        assert!(none["choices"][0]["message"].get("tool_calls").is_none());
        assert!(
            none["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .starts_with("<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>")
        );
    }

    fn openai_turn(
        harness: &Harness,
        body: Value,
        output: &str,
    ) -> (crate::anthropic::Turn, ToolChat) {
        let mut chat = convert_json(body).expect("converts");
        let turn = harness.turn(&mut chat.req, output);
        (turn, chat)
    }

    fn tool_request() -> Value {
        json!({
            "messages": [{ "role": "user", "content": "list files" }],
            "tools": [{ "type": "function", "function": {
                "name": "shell",
                "parameters": { "type": "object", "properties": { "command": { "type": "array" } } }
            }}],
            "max_tokens": 8,
            "stream": true,
            "stream_options": { "include_usage": true }
        })
    }

    const THINKING_OUTPUT: &str = "The user wants files.</think>\n\nLet me look.\n<tool_call>\n{\"name\": \"shell\", \"arguments\": {\"command\": [\"ls\"]}}\n</tool_call>";

    #[tokio::test]
    async fn streams_tool_calls_without_reasoning() {
        let harness = Harness::new(true);
        let (turn, chat) = openai_turn(&harness, tool_request(), THINKING_OUTPUT);
        let prompt_tokens = turn.input_tokens();
        let chunks: Vec<String> = chat_chunks(
            stream_turn(harness.state.clone(), turn),
            meta(),
            chat.calls,
            chat.include_usage,
            prompt_tokens,
        )
        .collect()
        .await;
        assert_eq!(chunks.last().map(String::as_str), Some("[DONE]"));
        let values: Vec<Value> = chunks[..chunks.len() - 1]
            .iter()
            .map(|chunk| serde_json::from_str(chunk).expect("chunk is JSON"))
            .collect();
        assert!(chunks.iter().all(|chunk| !chunk.contains("The user wants")));
        for value in &values {
            assert_eq!(value["object"], "chat.completion.chunk");
            assert_eq!(value["id"], values[0]["id"]);
        }
        assert_eq!(
            values[0]["choices"][0]["delta"],
            json!({ "role": "assistant" })
        );
        let text: String = values
            .iter()
            .filter_map(|value| value["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(text.trim_end(), "Let me look.");
        let calls: Vec<&Value> = values
            .iter()
            .filter_map(|value| value["choices"][0]["delta"].get("tool_calls"))
            .collect();
        assert_eq!(calls.len(), 1);
        let call = &calls[0][0];
        assert_eq!(call["index"], 0);
        assert!(call["id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["name"], "shell");
        assert_eq!(call["function"]["arguments"], "{\"command\":[\"ls\"]}");
        let finish = &values[values.len() - 2];
        assert_eq!(finish["choices"][0]["delta"], json!({}));
        assert_eq!(finish["choices"][0]["finish_reason"], "tool_calls");
        let usage = &values[values.len() - 1];
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["prompt_tokens"], prompt_tokens);
        assert_eq!(usage["usage"]["completion_tokens"], THINKING_OUTPUT.len());
        assert_eq!(
            usage["usage"]["total_tokens"],
            prompt_tokens + THINKING_OUTPUT.len()
        );
    }

    #[tokio::test]
    async fn stream_without_usage_ends_with_finish_then_done() {
        let harness = Harness::new(false);
        let mut body = tool_request();
        body["stream_options"] = Value::Null;
        let (turn, chat) = openai_turn(&harness, body, "Plain answer.");
        let chunks: Vec<String> = chat_chunks(
            stream_turn(harness.state.clone(), turn),
            meta(),
            chat.calls,
            chat.include_usage,
            0,
        )
        .collect()
        .await;
        assert_eq!(chunks.last().map(String::as_str), Some("[DONE]"));
        let finish: Value = serde_json::from_str(&chunks[chunks.len() - 2]).unwrap();
        assert_eq!(finish["choices"][0]["finish_reason"], "stop");
        assert!(finish.get("usage").is_none());
        let text: String = chunks[..chunks.len() - 1]
            .iter()
            .map(|chunk| serde_json::from_str::<Value>(chunk).unwrap())
            .filter_map(|value| {
                value["choices"][0]["delta"]["content"]
                    .as_str()
                    .map(str::to_owned)
            })
            .collect();
        assert_eq!(text, "Plain answer.");
    }

    #[tokio::test]
    async fn non_streaming_turn_returns_tool_calls() {
        let harness = Harness::new(true);
        let (turn, chat) = openai_turn(&harness, tool_request(), THINKING_OUTPUT);
        let prompt_tokens = turn.input_tokens();
        let generated = collect_turn(&harness.state, turn)
            .await
            .expect("turn completes");
        let body = completion_body(&meta(), generated, chat.calls, prompt_tokens);
        let message = &body["choices"][0]["message"];
        assert_eq!(message["content"], "Let me look.");
        assert_eq!(message["tool_calls"][0]["function"]["name"], "shell");
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(body["usage"]["completion_tokens"], THINKING_OUTPUT.len());
    }
}
