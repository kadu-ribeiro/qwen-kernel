use std::path::Path;
use std::sync::Arc;

use tokio::sync::Semaphore;

use crate::anthropic::{MessagesReq, Turn, start_turn};
use crate::engine::{EngineThread, FinishReason, Sampling, SlotEvent};
use crate::ffi::QkConfig;
use crate::http::AppState;
use crate::template::{ChatTemplate, TemplateMode};
use crate::tokenizer::{TOKEN_CONTROL, TOKEN_NORMAL, Tokenizer, TokenizerConfig, build_byte_maps};

pub(crate) struct Harness {
    pub(crate) state: AppState,
    engine: Option<EngineThread>,
}

impl Drop for Harness {
    fn drop(&mut self) {
        if let Some(engine) = self.engine.take() {
            engine.shutdown();
        }
    }
}

impl Harness {
    pub(crate) fn new(thinking: bool) -> Self {
        let (byte_to_char, _) = build_byte_maps();
        let mut tokens: Vec<String> = byte_to_char.iter().map(char::to_string).collect();
        tokens.push("<|im_start|>".to_owned());
        tokens.push("<|im_end|>".to_owned());
        let mut token_types = vec![TOKEN_NORMAL; tokens.len()];
        token_types[256] = TOKEN_CONTROL;
        token_types[257] = TOKEN_CONTROL;
        let tokenizer = Tokenizer::from_config(TokenizerConfig {
            pre: "qwen35".to_owned(),
            tokens,
            token_types,
            merges: Vec::new(),
            eos_token_id: 257,
            bos_token_id: 256,
            add_bos_token: false,
        })
        .expect("byte tokenizer builds");
        let engine = EngineThread::start(
            Path::new(env!("QK_STUB_LIB")),
            Path::new("stub.gguf"),
            QkConfig {
                n_slots: 2,
                n_ctx: 4096,
                chunk: 4,
            },
            None,
            false,
        )
        .expect("stub engine starts");
        let state = AppState {
            tokenizer: Arc::new(tokenizer),
            chat_template: Arc::new(
                ChatTemplate::new(Some("<think>".to_owned()), TemplateMode::Builtin)
                    .with_thinking(thinking),
            ),
            engine: engine.handle(),
            model_path: "stub.gguf".into(),
            model_alias: "stub".to_owned(),
            queue: Arc::new(Semaphore::new(8)),
        };
        Self {
            state,
            engine: Some(engine),
        }
    }

    pub(crate) fn turn(&self, req: &mut MessagesReq, output: &str) -> Turn {
        start_turn(&self.state, req, Sampling::GREEDY)
            .expect("turn starts")
            .replaying(script(output))
    }
}

pub(crate) fn script(output: &str) -> Vec<SlotEvent> {
    let ids: Vec<u32> = output.bytes().map(u32::from).collect();
    let mut events: Vec<SlotEvent> = ids
        .chunks(3)
        .map(|chunk| SlotEvent::Tokens(chunk.to_vec()))
        .collect();
    events.push(SlotEvent::Done {
        reason: FinishReason::Eos,
    });
    events
}
