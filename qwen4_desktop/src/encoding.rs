use anyhow::{Context, Result, anyhow, ensure};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{path::Path, sync::LazyLock};
use tokenizers::Tokenizer;

const TAGS: [&str; 9] = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
];
const TOOLS_HEADER: &str = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_EXAMPLE: &str =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const TEXT_ESCAPE: &str = "@qwen4-json ";
const RESULT_CUT: &str = "\n...[truncated]";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Effort {
    #[default]
    Off,
    Low,
    High,
    Xhigh,
}

impl Effort {
    pub(crate) const ALL: [Self; 4] = [Self::Off, Self::Low, Self::High, Self::Xhigh];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ToolCall {
    pub(crate) name: String,
    pub(crate) arguments: Map<String, Value>,
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct Reply {
    pub(crate) content: String,
    pub(crate) reasoning: String,
    pub(crate) calls: Vec<ToolCall>,
}

pub(crate) struct Qwen4ChatEncoder {
    tokenizer: Tokenizer,
    ids: [u32; 9],
}

impl Qwen4ChatEncoder {
    pub(crate) fn from_file(path: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(path)
            .map_err(|err| anyhow!("{err}"))
            .with_context(|| format!("Не удалось загрузить {}", path.display()))?;
        Self::new(tokenizer)
    }

    fn new(tokenizer: Tokenizer) -> Result<Self> {
        let mut encoder = Self {
            tokenizer,
            ids: [0; 9],
        };
        for (index, tag) in TAGS.into_iter().enumerate() {
            let ids = encoder.segment(tag, true)?;
            let [id] = ids[..] else {
                return Err(anyhow!("Маркер {tag} не является отдельным токеном"));
            };
            ensure!(
                !encoder.ids[..index].contains(&id),
                "Совпадающие ID маркеров протокола"
            );
            ensure!(
                !encoder.segment(tag, false)?.contains(&id),
                "Маркер {tag} разрешён в обычном тексте"
            );
            encoder.ids[index] = id;
        }
        Ok(encoder)
    }

    pub(crate) fn stop_ids(&self) -> [u32; 2] {
        [self.ids[0], self.ids[2]]
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }

    fn segment(&mut self, text: &str, special: bool) -> Result<Vec<u32>> {
        // Like LocalTokenizer in web_chat.py: this flag *splits* special spellings.
        self.tokenizer.set_encode_special_tokens(!special);
        Ok(self
            .tokenizer
            .encode(text, false)
            .map_err(|err| anyhow!("{err}"))?
            .get_ids()
            .to_vec())
    }

    fn add(&mut self, out: &mut Vec<u32>, text: &str, special: bool) -> Result<()> {
        if !text.is_empty() {
            out.extend(self.segment(text, special)?);
        }
        Ok(())
    }

    pub(crate) fn preface(
        &mut self,
        effort: Effort,
        system: &str,
        facts: &str,
        tools: &[Value],
    ) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        self.add(&mut out, "<|im_start|>system\n", true)?;
        self.add(
            &mut out,
            &format!("Reasoning effort is set to {}.", effort.label()),
            false,
        )?;
        if !tools.is_empty() {
            self.add(&mut out, TOOLS_HEADER, true)?;
            for tool in tools {
                let schema = if tool.get("type").and_then(Value::as_str) == Some("function")
                    && tool.get("function").is_some()
                {
                    tool.clone()
                } else {
                    serde_json::json!({"type": "function", "function": tool.get("function").unwrap_or(tool)})
                };
                self.add(&mut out, &prompt_json(&schema), false)?;
                self.add(&mut out, "\n", true)?;
            }
            self.add(&mut out, TOOLS_EXAMPLE, true)?;
            self.add(&mut out, "<tool_call>\n", true)?;
            self.add(&mut out, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n", false)?;
            self.add(&mut out, "</tool_call>", true)?;
            self.add(&mut out, "\nString parameters are literal text. Do not add quotes unless they are part of the value. If a value contains a line equal to </parameter> or begins with @qwen4-json followed by a space, put @qwen4-json and a space before its JSON string encoding.", false)?;
        }
        self.add(&mut out, "<|im_end|>\n", true)?;
        let facts = facts.trim();
        let own_system = if facts.is_empty() {
            system.to_owned()
        } else {
            format!("{system}\n\nФакты, которые нужно помнить:\n{facts}")
        };
        if !own_system.is_empty() {
            self.add(&mut out, "<|im_start|>system\n", true)?;
            self.add(&mut out, &own_system, false)?;
            self.add(&mut out, "<|im_end|>\n", true)?;
        }
        Ok(out)
    }

    pub(crate) fn user(&mut self, out: &mut Vec<u32>, content: &str) -> Result<()> {
        self.add(out, "<|im_start|>user\n", true)?;
        self.add(out, content, false)?;
        self.add(out, "<|im_end|>\n", true)
    }

    pub(crate) fn assistant(
        &mut self,
        out: &mut Vec<u32>,
        content: &str,
        reasoning: &str,
        calls: impl IntoIterator<Item = impl std::borrow::Borrow<ToolCall>>,
    ) -> Result<()> {
        self.add(out, "<|im_start|>assistant\n", true)?;
        self.add(out, "<think>", true)?;
        self.add(out, reasoning.trim(), false)?;
        self.add(out, "</think>", true)?;
        self.add(out, content.trim(), false)?;
        for call in calls {
            let call = call.borrow();
            let mut body = format!("<function={}>\n", call.name);
            for (key, value) in &call.arguments {
                let value = match value {
                    Value::String(text)
                        if text.starts_with(TEXT_ESCAPE)
                            || text.ends_with('\r')
                            || text.lines().any(|line| line == "</parameter>")
                            || (crate::tools::integer_parameter(&call.name, key)
                                && serde_json::from_str::<u64>(text).is_ok()) =>
                    {
                        format!("{TEXT_ESCAPE}{}", prompt_json(value))
                    }
                    Value::String(text) => text.clone(),
                    _ => prompt_json(value),
                };
                use std::fmt::Write as _;
                let _ = write!(body, "<parameter={key}>\n{value}\n</parameter>\n");
            }
            body.push_str("</function>\n");
            self.add(out, "<tool_call>\n", true)?;
            self.add(out, &body, false)?;
            self.add(out, "</tool_call>", true)?;
        }
        self.add(out, "<|im_end|>\n", true)
    }

    pub(crate) fn generation_prefix(&mut self, effort: Effort) -> Result<Vec<u32>> {
        let mut out = self.segment("<|im_start|>assistant\n", true)?;
        out.push(self.ids[7]); // Thinking started in the prompt, not in the reply.
        if effort == Effort::Off {
            out.push(self.ids[8]);
        }
        Ok(out)
    }

    /// Append the fixed framing and return the position for the result's data.
    pub(crate) fn tool_result_frame(&mut self, out: &mut Vec<u32>, legacy: bool) -> Result<usize> {
        self.add(out, "<|im_start|>tool\n", true)?;
        if legacy {
            self.add(out, "<tool_response>\n", true)?;
        }
        let body = out.len();
        if legacy {
            self.add(out, "\n</tool_response>", true)?;
        }
        self.add(out, "\n<|im_end|>\n", true)?;
        Ok(body)
    }

    pub(crate) fn tool_result_tokens(&mut self, content: &str, limit: usize) -> Result<Vec<u32>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut ids = self.segment(content, false)?;
        if ids.len() <= limit {
            return Ok(ids);
        }
        let mut marker = self.segment(RESULT_CUT, false)?;
        if marker.len() > limit {
            marker.clear();
        }
        let cut = limit - marker.len();
        // A byte-level token boundary can still be in the middle of a UTF-8
        // character. Back up over at most the three bytes of a partial scalar.
        let mut keep = 0;
        for end in (cut.saturating_sub(3)..=cut).rev() {
            if content.starts_with(&self.decode(&ids[..end], false)?) {
                keep = end;
                break;
            }
        }
        ids.truncate(keep);
        ids.extend(marker);
        Ok(ids)
    }

    fn decode(&self, tokens: &[u32], skip: bool) -> Result<String> {
        self.tokenizer
            .decode(tokens, skip)
            .map_err(|err| anyhow!("{err}"))
    }

    /// Consumes committed *generated* IDs. The think prefill is implicit, but
    /// tolerate an explicit opening token if the model repeats it.
    pub(crate) fn parse_assistant_response_ids(
        &self,
        ids: &[u32],
        effort: Effort,
    ) -> Result<Reply> {
        let [
            eos,
            _,
            im_end,
            call_open,
            call_close,
            _,
            _,
            think_open,
            think_close,
        ] = self.ids;
        let stop = ids
            .iter()
            .position(|&id| id == eos || id == im_end)
            .unwrap_or(ids.len());
        let mut ids = &ids[..stop];
        let mut reply = Reply::default();
        let explicit = ids.first() == Some(&think_open);
        if effort != Effort::Off || explicit {
            ids = &ids[usize::from(explicit)..];
            let close = ids
                .iter()
                .position(|&i| i == think_close)
                .context("Блок <think> не закрыт")?;
            reply.reasoning = self.decode(&ids[..close], true)?;
            ids = &ids[close + 1..];
        }

        let first = ids
            .iter()
            .position(|&id| id == call_open)
            .unwrap_or(ids.len());
        ensure!(
            !ids[..first].iter().any(|id| self.ids.contains(id)),
            "Неожиданный маркер в ответе"
        );
        reply.content = self.decode(&ids[..first], true)?;
        ids = &ids[first..];
        while let Some((&open, tail)) = ids.split_first() {
            ensure!(
                open == call_open,
                "Неожиданное содержимое после вызова инструмента"
            );
            let close = tail
                .iter()
                .position(|&id| id == call_close)
                .context("Блок <tool_call> не закрыт")?;
            ensure!(
                !tail[..close].iter().any(|id| self.ids.contains(id)),
                "Вложенный управляющий токен в аргументах"
            );
            reply
                .calls
                .push(parse_call(&self.decode(&tail[..close], false)?)?);
            ids = &tail[close + 1..];
            // Qwen may emit ordinary whitespace before another call or EOS.
            let next = ids
                .iter()
                .position(|&id| id == call_open)
                .unwrap_or(ids.len());
            ensure!(
                !ids[..next].iter().any(|id| self.ids.contains(id))
                    && self.decode(&ids[..next], true)?.trim().is_empty(),
                "Неожиданное содержимое после вызова инструмента"
            );
            ids = &ids[next..];
        }
        Ok(reply)
    }

    pub(crate) fn stream(
        &self,
        effort: Effort,
    ) -> impl FnMut(&[u32], &mut Reply) -> Result<()> + '_ {
        enum Part {
            Reasoning,
            Answer,
            Hidden,
        }
        let [
            eos,
            _,
            im_end,
            call_open,
            _,
            response_open,
            _,
            think_open,
            think_close,
        ] = self.ids;
        let mut part = if effort == Effort::Off {
            Part::Answer
        } else {
            Part::Reasoning
        };
        let mut first = true;
        let mut reasoning = self.tokenizer.decode_stream(true);
        let mut answer = self.tokenizer.decode_stream(true);
        move |ids, reply| {
            for &id in ids {
                if std::mem::take(&mut first) && id == think_open {
                    part = Part::Reasoning;
                } else if [eos, im_end].contains(&id) {
                    part = Part::Hidden;
                } else {
                    match part {
                        Part::Reasoning if id == think_close => part = Part::Answer,
                        Part::Answer if id == call_open || id == response_open => {
                            part = Part::Hidden
                        }
                        Part::Reasoning => {
                            if let Some(text) =
                                reasoning.step(id).map_err(|err| anyhow!("{err}"))?
                            {
                                reply.reasoning.push_str(&text);
                            }
                        }
                        Part::Answer => {
                            if let Some(text) = answer.step(id).map_err(|err| anyhow!("{err}"))? {
                                reply.content.push_str(&text);
                            }
                        }
                        Part::Hidden => {}
                    }
                }
            }
            Ok(())
        }
    }
}

fn parse_call(body: &str) -> Result<ToolCall> {
    static PARAM: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\A<parameter=([a-zA-Z0-9_]{1,64})>\r?\n(?s:(.*?))\r?\n</parameter>\r?\n")
            .unwrap()
    });
    let (header, rest) = body
        .strip_prefix("\r\n")
        .or_else(|| body.strip_prefix('\n'))
        .and_then(|s| s.split_once('\n'))
        .context("Нет заголовка <function>")?;
    let name = header
        .trim_end_matches('\r')
        .strip_prefix("<function=")
        .and_then(|s| s.strip_suffix('>'))
        .context("Нет имени инструмента")?;
    ensure!(
        !name.is_empty()
            && name.len() <= 64
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
        "Некорректное имя инструмента"
    );
    let mut rest = rest
        .strip_suffix("</function>\r\n")
        .or_else(|| rest.strip_suffix("</function>\n"))
        .context("Не закрыт блок <function>")?;
    let mut arguments = Map::new();
    while !rest.is_empty() {
        let param = PARAM
            .captures(rest)
            .context("Некорректная разметка <parameter>")?;
        let key = &param[1];
        let raw = param.get(2).unwrap().as_str();
        let value = if let Some(encoded) = raw.strip_prefix(TEXT_ESCAPE) {
            Value::String(
                serde_json::from_str(encoded).context("Ожидалась экранированная JSON-строка")?,
            )
        } else if crate::tools::integer_parameter(name, key) {
            serde_json::from_str::<u64>(raw)
                .map_or_else(|_| Value::String(raw.to_owned()), Value::from)
        } else {
            Value::String(raw.to_owned())
        };
        ensure!(
            arguments.insert(key.to_owned(), value).is_none(),
            "Повтор параметра {key}"
        );
        rest = &rest[param.get(0).unwrap().end()..];
    }
    Ok(ToolCall {
        name: name.into(),
        arguments,
    })
}

// Match the Python prompt formatter's spacing and insertion order for BPE parity.
fn prompt_json(value: &Value) -> String {
    match value {
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(prompt_json).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(fields) => format!(
            "{{{}}}",
            fields
                .iter()
                .map(|(key, value)| {
                    format!(
                        "{}: {}",
                        serde_json::Value::String(key.clone()),
                        prompt_json(value)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => value.to_string(),
    }
}

#[cfg(test)]
pub(crate) mod tests;
