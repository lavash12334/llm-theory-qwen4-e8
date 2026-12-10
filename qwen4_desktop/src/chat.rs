use crate::{
    encoding::{Effort, Qwen4ChatEncoder, Reply, ToolCall},
    engine::{Sampling, Window},
};
use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;

pub(crate) const MAX_ANSWER: usize = 65_536;
pub(crate) const MAX_TOOL_ROUNDS: usize = 8;
const MAX_TOOL_BODY: usize = 1024;
const FOLLOW_UP_TOKENS: usize = 256;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Settings {
    pub(crate) model: Option<PathBuf>,
    pub(crate) window: Window,
    pub(crate) effort: Effort,
    pub(crate) max_new_tokens: usize,
    pub(crate) sampling: Sampling,
    pub(crate) tools: bool,
    pub(crate) workspace: Option<PathBuf>,
    pub(crate) legacy_tool_responses: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model: None,
            window: Window::C512,
            effort: Effort::Off,
            max_new_tokens: 8192,
            sampling: Sampling::default(),
            tools: false,
            workspace: None,
            legacy_tool_responses: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(crate) enum Outcome {
    Completed(String),
    Failed(String),
    Rejected,
    Cancelled,
}

impl Outcome {
    pub(crate) fn model_text(&self) -> &str {
        match self {
            Self::Completed(result) | Self::Failed(result) => result,
            Self::Rejected => "User declined tool execution.",
            Self::Cancelled => "Tool execution was interrupted or not started.",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct ToolCard {
    pub(crate) call: ToolCall,
    pub(crate) outcome: Option<Outcome>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct Step {
    pub(crate) content: String,
    pub(crate) reasoning: String,
    pub(crate) tools: Vec<ToolCard>,
}

impl From<Reply> for Step {
    fn from(reply: Reply) -> Self {
        Self {
            content: reply.content,
            reasoning: reply.reasoning,
            tools: reply
                .calls
                .into_iter()
                .map(|call| ToolCard {
                    call,
                    outcome: None,
                })
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct Turn {
    pub(crate) user: String,
    pub(crate) steps: Vec<Step>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub(crate) struct Chat {
    pub(crate) turns: Vec<Turn>,
    pub(crate) system_prompt: String,
    pub(crate) pinned_facts: String,
}

impl Default for Chat {
    fn default() -> Self {
        Self {
            turns: Vec::new(),
            system_prompt: "You are a helpful assistant.".into(),
            pinned_facts: String::new(),
        }
    }
}

impl Chat {
    pub(crate) fn title(&self) -> String {
        self.turns.first().map_or_else(
            || "Новый чат".into(),
            |turn| {
                let title = turn.user.lines().next().unwrap_or("").trim();
                let mut chars = title.chars();
                let mut shortened: String = chars.by_ref().take(34).collect();
                if chars.next().is_some() {
                    shortened.push('…');
                }
                shortened
            },
        )
    }

    pub(crate) fn cancel_pending_tools(&mut self) {
        for card in self
            .turns
            .iter_mut()
            .flat_map(|turn| &mut turn.steps)
            .flat_map(|step| &mut step.tools)
        {
            card.outcome.get_or_insert(Outcome::Cancelled);
        }
    }
}

#[derive(Debug)]
pub(crate) struct PromptPlan {
    pub(crate) tokens: Vec<u32>,
    pub(crate) max_new_tokens: usize,
    pub(crate) dropped_turns: usize,
}

pub(crate) fn plan_prompt(
    encoder: &mut Qwen4ChatEncoder,
    chat: &Chat,
    settings: &Settings,
    schemas: &[Value],
) -> Result<PromptPlan> {
    let (current, past) = chat
        .turns
        .split_last()
        .context("Нет сообщения для отправки")?;
    ensure!(!current.user.trim().is_empty(), "Введите сообщение");
    ensure!(
        !settings.tools || settings.window != Window::C512,
        "Инструменты требуют окно контекста от 32k"
    );
    let size = settings.window.size();
    let preface = encoder.preface(
        settings.effort,
        &chat.system_prompt,
        &chat.pinned_facts,
        schemas,
    )?;
    let current = encode_turn(encoder, current, settings)?;
    let suffix = encoder.generation_prefix(settings.effort)?;
    let base_size = preface.len() + current.frame.len() + suffix.len();
    ensure!(
        base_size < size,
        "Запрос без истории занимает {base_size} токенов при окне {}. Сократи сообщение, настройки или выбери большее окно.",
        settings.window.label()
    );
    let requested = settings.max_new_tokens.clamp(1, MAX_ANSWER);
    let reply_floor = requested.min(FOLLOW_UP_TOKENS);
    let current = current.render(encoder, (size - base_size).saturating_sub(reply_floor))?;
    let remaining = size - (preface.len() + current.len() + suffix.len());
    // Keep some headroom for a future result frame and its next reply, when
    // there is enough room. Already collected results take priority over it.
    let reserve = if settings.tools {
        (reply_floor + FOLLOW_UP_TOKENS).min(remaining.saturating_sub(reply_floor))
    } else {
        0
    };
    let max_new_tokens = requested.min(remaining - reserve);

    // Keep the newest contiguous whole turns. Never discard the current
    // question or split a call from its tool result to make the prompt fit.
    let mut room = remaining - reserve - max_new_tokens;
    let mut kept = Vec::new();
    for turn in past.iter().rev() {
        if room == 0 {
            break;
        }
        let encoded = encode_turn(encoder, turn, settings)?;
        if encoded.frame.len() > room {
            break;
        }
        let result_room = room - encoded.frame.len();
        let ids = encoded.render(encoder, result_room)?;
        room -= ids.len();
        kept.push(ids);
    }
    let dropped_turns = past.len() - kept.len();
    let mut tokens = preface;
    tokens.extend(kept.into_iter().rev().flatten());
    tokens.extend(current);
    tokens.extend(suffix);
    Ok(PromptPlan {
        tokens,
        max_new_tokens,
        dropped_turns,
    })
}

struct EncodedTurn<'a> {
    frame: Vec<u32>,
    results: Vec<(usize, &'a str)>,
}

impl EncodedTurn<'_> {
    fn render(self, encoder: &mut Qwen4ChatEncoder, room: usize) -> Result<Vec<u32>> {
        let per_result = room
            .checked_div(self.results.len())
            .unwrap_or(0)
            .min(MAX_TOOL_BODY);
        if per_result == 0 {
            return Ok(self.frame);
        }
        let mut ids = Vec::with_capacity(self.frame.len());
        let mut previous = 0;
        for (at, text) in self.results {
            ids.extend_from_slice(&self.frame[previous..at]);
            ids.extend(encoder.tool_result_tokens(text, per_result)?);
            previous = at;
        }
        ids.extend_from_slice(&self.frame[previous..]);
        Ok(ids)
    }
}

fn encode_turn<'a>(
    encoder: &mut Qwen4ChatEncoder,
    turn: &'a Turn,
    settings: &Settings,
) -> Result<EncodedTurn<'a>> {
    let mut frame = Vec::new();
    let mut results = Vec::new();
    encoder.user(&mut frame, &turn.user)?;
    for step in &turn.steps {
        encoder.assistant(
            &mut frame,
            &step.content,
            &step.reasoning,
            step.tools.iter().map(|card| &card.call),
        )?;
        for card in &step.tools {
            let text = card
                .outcome
                .as_ref()
                .unwrap_or(&Outcome::Cancelled)
                .model_text();
            let at = encoder.tool_result_frame(&mut frame, settings.legacy_tool_responses)?;
            results.push((at, text));
        }
    }
    Ok(EncodedTurn { frame, results })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::tests::{fixture, render};

    fn turn(user: &str) -> Turn {
        Turn {
            user: user.into(),
            steps: vec![],
        }
    }

    #[test]
    fn keeps_latest_complete_turns_that_fit_and_does_not_mutate_history() {
        let old = Turn {
            user: "старый".repeat(80),
            steps: vec![Step {
                content: "old only".into(),
                ..Step::default()
            }],
        };
        let chat = Chat {
            turns: vec![old, turn("предыдущий"), turn("текущий")],
            ..Chat::default()
        };
        let settings = Settings {
            max_new_tokens: 64,
            ..Settings::default()
        };
        let plan = plan_prompt(&mut fixture(), &chat, &settings, &[]).unwrap();
        assert_eq!(plan.dropped_turns, 1);
        assert_eq!(plan.max_new_tokens, 64);
        assert_eq!(chat.turns.len(), 3);
    }

    #[test]
    fn fits_answer_within_the_context_and_never_truncates_the_current_question() {
        let mut chat = Chat {
            turns: vec![turn(&"а".repeat(190))],
            ..Chat::default()
        };
        let plan = plan_prompt(&mut fixture(), &chat, &Settings::default(), &[]).unwrap();
        assert!(plan.max_new_tokens > 0 && plan.max_new_tokens < 256);
        assert_eq!(plan.tokens.len() + plan.max_new_tokens, 512);
        chat.turns[0].user.push_str(&"а".repeat(100));
        assert!(plan_prompt(&mut fixture(), &chat, &Settings::default(), &[]).is_err());
    }

    fn result(text: String) -> ToolCard {
        ToolCard {
            call: ToolCall {
                name: "list_dir".into(),
                arguments: Default::default(),
            },
            outcome: Some(Outcome::Completed(text)),
        }
    }

    #[test]
    fn large_tool_outputs_are_bounded_without_altering_saved_results() {
        let huge = format!("FIRST:{}:END-FIRST", "Я".repeat(12_000));
        let chat = Chat {
            turns: vec![Turn {
                user: "List files".into(),
                steps: vec![Step {
                    tools: vec![
                        result(huge.clone()),
                        result(format!("SECOND:{}:END-SECOND", "Б".repeat(12_000))),
                    ],
                    ..Step::default()
                }],
            }],
            ..Chat::default()
        };
        let settings = Settings {
            window: Window::C32k,
            tools: true,
            max_new_tokens: 256,
            ..Settings::default()
        };
        let mut encoder = fixture();
        let plan = plan_prompt(&mut encoder, &chat, &settings, &[]).unwrap();
        let wire = render(&encoder, &plan.tokens);
        assert!(plan.tokens.len() < 3_000);
        assert_eq!(plan.max_new_tokens, 256);
        assert_eq!(wire.matches("...[truncated]").count(), 2);
        assert!(
            wire.contains("<|im_start|>tool\nFIRST:Я")
                && wire.contains("<|im_start|>tool\nSECOND:Б")
        );
        assert!(!wire.contains("END-FIRST") && !wire.contains("END-SECOND"));
        assert!(!wire.contains('\u{fffd}'), "cut a Cyrillic code point");
        assert_eq!(
            chat.turns[0].steps[0].tools[0].outcome,
            Some(Outcome::Completed(huge))
        );
    }

    #[test]
    fn a_tool_result_yields_to_the_reply_in_a_nearly_full_window() {
        let user = format!("{}question end", "x".repeat(32_000));
        let chat = Chat {
            turns: vec![Turn {
                user,
                steps: vec![Step {
                    tools: vec![result(format!("Result: {}", "z".repeat(1_500)))],
                    ..Step::default()
                }],
            }],
            ..Chat::default()
        };
        let settings = Settings {
            window: Window::C32k,
            tools: true,
            max_new_tokens: 256,
            ..Settings::default()
        };
        let mut encoder = fixture();
        let plan = plan_prompt(&mut encoder, &chat, &settings, &[]).unwrap();
        assert_eq!(plan.max_new_tokens, 256);
        assert!(plan.tokens.len() + plan.max_new_tokens <= 32_768);
        let wire = render(&encoder, &plan.tokens);
        assert!(
            wire.contains("question end<|im_end|>") && wire.contains("<|im_start|>tool\nResult: ")
        );
    }

    #[test]
    fn a_large_generation_request_leaves_headroom_for_the_first_tool_round() {
        let chat = Chat {
            turns: vec![turn("List files")],
            ..Chat::default()
        };
        let settings = Settings {
            window: Window::C32k,
            tools: true,
            max_new_tokens: MAX_ANSWER,
            ..Settings::default()
        };
        let plan = plan_prompt(&mut fixture(), &chat, &settings, &[]).unwrap();
        assert!(plan.tokens.len() + plan.max_new_tokens < settings.window.size());
    }
}
