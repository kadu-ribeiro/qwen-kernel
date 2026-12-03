mod common;

use futures::StreamExt;
use reqwest::StatusCode;
use serde_json::{Value, json};

use common::{spawn_server, spawn_server_with_ctx, write_toy_gguf};

fn recur(seed: u32, n: usize) -> Vec<u32> {
    let mut prev = seed;
    let mut out = Vec::new();
    for _ in 0..n {
        let next = prev.wrapping_mul(1_103_515_245).wrapping_add(12_345) % 248_000;
        out.push(next);
        prev = next;
    }
    out
}

#[tokio::test]
async fn health_tokenize_detokenize_and_completion() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let model = write_toy_gguf(&dir.path().join("toy.gguf"))?;
    let server = spawn_server(&model, 8, 2).await?;
    let client = reqwest::Client::new();

    let health: Value = client
        .get(format!("{}/health", server.base_url))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(health["status"], "ok");

    let tok: Value = client
        .post(format!("{}/tokenize", server.base_url))
        .json(&json!({"content":"abc"}))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(tok["tokens"], json!([257]));

    let detok: Value = client
        .post(format!("{}/detokenize", server.base_url))
        .json(&json!({"tokens":[257]}))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(detok["content"], "abc");

    let completion: Value = client
        .post(format!("{}/completion", server.base_url))
        .json(&json!({"prompt":[5,6,8],"n_predict":4,"return_tokens":true}))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(completion["stop_type"], "limit");
    assert_eq!(completion["tokens"], json!(recur(8, 4)));
    Ok(())
}

#[tokio::test]
async fn completion_stream_and_eos() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let model = write_toy_gguf(&dir.path().join("toy.gguf"))?;
    let server = spawn_server(&model, 8, 2).await?;
    let client = reqwest::Client::new();

    let mut stream = client
        .post(format!("{}/completion", server.base_url))
        .json(&json!({"prompt":[5,6,8],"n_predict":4,"stream":true,"return_tokens":true}))
        .send()
        .await?
        .bytes_stream();
    let mut body = Vec::new();
    while let Some(chunk) = stream.next().await {
        body.extend(chunk?);
    }
    let text = String::from_utf8(body)?;
    assert!(text.contains("\"stop\":true"));
    assert!(text.contains(&recur(8, 4)[0].to_string()));

    let eos: Value = client
        .post(format!("{}/completion", server.base_url))
        .json(&json!({"prompt":[7,9],"n_predict":8,"return_tokens":true}))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(eos["stop_type"], "eos");
    assert_eq!(eos["tokens"], json!(recur(9, 3)));
    Ok(())
}

#[tokio::test]
async fn malformed_and_bad_ids_are_structured_errors() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let model = write_toy_gguf(&dir.path().join("toy.gguf"))?;
    let server = spawn_server(&model, 1, 1).await?;
    let client = reqwest::Client::new();

    let bad_json = client
        .post(format!("{}/tokenize", server.base_url))
        .header("content-type", "application/json")
        .body("{")
        .send()
        .await?;
    assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);
    let body: Value = bad_json.json().await?;
    assert_eq!(body["error"]["type"], "invalid_request_error");

    let bad_ids = client
        .post(format!("{}/detokenize", server.base_url))
        .json(&json!({"tokens":[999999]}))
        .send()
        .await?;
    assert_eq!(bad_ids.status(), StatusCode::BAD_REQUEST);
    Ok(())
}

#[tokio::test]
async fn anthropic_messages_non_streaming() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let model = write_toy_gguf(&dir.path().join("toy.gguf"))?;
    let server = spawn_server(&model, 8, 2).await?;
    let client = reqwest::Client::new();

    let response = client
        .post(format!("{}/v1/messages", server.base_url))
        .json(&json!({
            "model": "claude-test",
            "max_tokens": 4,
            "system": "be brief",
            "messages": [{"role": "user", "content": "abc"}]
        }))
        .send()
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = response.json().await?;
    assert_eq!(body["type"], "message");
    assert_eq!(body["role"], "assistant");
    assert_eq!(body["model"], "claude-test");
    assert_eq!(body["stop_reason"], "max_tokens");
    assert!(body["content"].is_array());
    assert!(body["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(body["usage"]["output_tokens"], 4);

    let count: Value = client
        .post(format!("{}/v1/messages/count_tokens", server.base_url))
        .json(&json!({
            "model": "claude-test",
            "messages": [{"role": "user", "content": "abc"}]
        }))
        .send()
        .await?
        .json()
        .await?;
    assert!(count["input_tokens"].as_u64().unwrap() > 0);

    let bad = client
        .post(format!("{}/v1/messages", server.base_url))
        .json(&json!({"model": "claude-test", "max_tokens": 4, "messages": []}))
        .send()
        .await?;
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
    let bad_body: Value = bad.json().await?;
    assert_eq!(bad_body["type"], "error");
    assert_eq!(bad_body["error"]["type"], "invalid_request_error");
    Ok(())
}

#[tokio::test]
async fn anthropic_messages_streaming_protocol() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let model = write_toy_gguf(&dir.path().join("toy.gguf"))?;
    let server = spawn_server(&model, 8, 2).await?;
    let client = reqwest::Client::new();

    let response = client
        .post(format!("{}/v1/messages", server.base_url))
        .json(&json!({
            "model": "claude-test",
            "max_tokens": 4,
            "stream": true,
            "messages": [{"role": "user", "content": "abc"}]
        }))
        .send()
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .starts_with("text/event-stream")
    );
    let mut stream = response.bytes_stream();
    let mut body = Vec::new();
    while let Some(chunk) = stream.next().await {
        body.extend(chunk?);
    }
    let text = String::from_utf8(body)?;
    let events: Vec<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix("event: "))
        .collect();
    assert_eq!(events.first(), Some(&"message_start"));
    assert!(events.contains(&"message_delta"));
    assert_eq!(events.last(), Some(&"message_stop"));
    let start_data = text
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("first data line");
    let start: Value = serde_json::from_str(start_data)?;
    assert_eq!(start["type"], "message_start");
    assert!(start["message"]["usage"]["input_tokens"].as_u64().unwrap() > 0);
    let delta_data = text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str::<Value>(data).unwrap())
        .find(|value| value["type"] == "message_delta")
        .expect("message_delta event");
    assert_eq!(delta_data["delta"]["stop_reason"], "max_tokens");
    assert_eq!(delta_data["usage"]["output_tokens"], 4);
    Ok(())
}

#[tokio::test]
async fn concurrent_requests_do_not_mix_tokens() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let model = write_toy_gguf(&dir.path().join("toy.gguf"))?;
    let server = spawn_server(&model, 4, 2).await?;
    let client = reqwest::Client::new();
    let mut tasks = Vec::new();
    for seed in [8u32, 9, 10, 11] {
        let client = client.clone();
        let url = format!("{}/completion", server.base_url);
        tasks.push(tokio::spawn(async move {
            let body: Value = client
                .post(url)
                .json(&json!({"prompt":[seed],"n_predict":4,"return_tokens":true}))
                .send()
                .await?
                .json()
                .await?;
            anyhow::Ok((seed, body["tokens"].clone()))
        }));
    }
    for task in tasks {
        let (seed, tokens) = task.await??;
        assert_eq!(tokens, json!(recur(seed, 4)));
    }
    Ok(())
}

fn chat_tool_request(stream: bool) -> Value {
    json!({
        "model": "qwen",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "list files"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "shell", "arguments": "{\"command\":[\"ls\"]}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "a.txt"}
        ],
        "tools": [{"type": "function", "function": {
            "name": "shell",
            "description": "run a command",
            "parameters": {"type": "object", "properties": {"command": {"type": "array"}}}
        }}],
        "tool_choice": "auto",
        "parallel_tool_calls": true,
        "max_completion_tokens": 4,
        "stream": stream,
        "stream_options": {"include_usage": true},
        "reasoning_effort": "high"
    })
}

#[tokio::test]
async fn openai_chat_with_tools_non_streaming() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let model = write_toy_gguf(&dir.path().join("toy.gguf"))?;
    let server = spawn_server_with_ctx(&model, 8, 2, 2048).await?;
    let client = reqwest::Client::new();

    let response = client
        .post(format!("{}/v1/chat/completions", server.base_url))
        .json(&chat_tool_request(false))
        .send()
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = response.json().await?;
    assert_eq!(body["object"], "chat.completion");
    assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert!(body["created"].as_u64().unwrap() > 0);
    let choice = &body["choices"][0];
    assert_eq!(choice["index"], 0);
    assert_eq!(choice["message"]["role"], "assistant");
    assert!(choice["message"]["content"].is_string());
    assert_eq!(choice["finish_reason"], "length");
    let prompt_tokens = body["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(prompt_tokens > 0);
    assert_eq!(body["usage"]["completion_tokens"], 4);
    assert_eq!(body["usage"]["total_tokens"], prompt_tokens + 4);

    let bad = client
        .post(format!("{}/v1/chat/completions", server.base_url))
        .json(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"description": "no name"}}]
        }))
        .send()
        .await?;
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
    let bad_body: Value = bad.json().await?;
    assert_eq!(bad_body["error"]["type"], "invalid_request_error");
    Ok(())
}

#[tokio::test]
async fn openai_chat_with_tools_streaming() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let model = write_toy_gguf(&dir.path().join("toy.gguf"))?;
    let server = spawn_server_with_ctx(&model, 8, 2, 2048).await?;
    let client = reqwest::Client::new();

    let response = client
        .post(format!("{}/v1/chat/completions", server.base_url))
        .json(&chat_tool_request(true))
        .send()
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .starts_with("text/event-stream")
    );
    let mut stream = response.bytes_stream();
    let mut body = Vec::new();
    while let Some(chunk) = stream.next().await {
        body.extend(chunk?);
    }
    let text = String::from_utf8(body)?;
    let data: Vec<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    assert_eq!(data.last(), Some(&"[DONE]"));
    let chunks: Vec<Value> = data[..data.len() - 1]
        .iter()
        .map(|chunk| serde_json::from_str(chunk).unwrap())
        .collect();
    assert!(chunks.len() >= 3);
    for chunk in &chunks {
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["id"], chunks[0]["id"]);
    }
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let finish = &chunks[chunks.len() - 2];
    assert_eq!(finish["choices"][0]["delta"], json!({}));
    assert_eq!(finish["choices"][0]["finish_reason"], "length");
    let usage = &chunks[chunks.len() - 1];
    assert_eq!(usage["choices"], json!([]));
    assert!(usage["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
    assert_eq!(usage["usage"]["completion_tokens"], 4);
    Ok(())
}

#[tokio::test]
async fn openai_chat_without_tools_keeps_legacy_shape() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let model = write_toy_gguf(&dir.path().join("toy.gguf"))?;
    let server = spawn_server(&model, 8, 2).await?;
    let client = reqwest::Client::new();

    let body: Value = client
        .post(format!("{}/v1/chat/completions", server.base_url))
        .json(&json!({
            "messages": [{"role": "user", "content": "abc"}],
            "tools": [],
            "max_tokens": 4
        }))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(body["object"], "chat.completion");
    assert!(body.get("created").is_none());
    assert_eq!(
        body["choices"][0]["message"]
            .as_object()
            .unwrap()
            .keys()
            .collect::<Vec<_>>(),
        vec!["role", "content"]
    );
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["usage"]["completion_tokens"], 4);
    Ok(())
}
