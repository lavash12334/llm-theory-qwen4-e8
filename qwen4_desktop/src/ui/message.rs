use super::{ACCENT, BORDER, CARD, INK, MUTED, RAISED, WARN};
use crate::{
    chat::{Outcome, Step, ToolCard},
    worker::CallId,
};
use eframe::egui::{self, CollapsingHeader, Frame, Label, RichText, Ui};

#[derive(Debug, PartialEq)]
enum Block<'a> {
    Text(&'a str),
    Code { lang: &'a str, text: &'a str },
}

fn blocks(text: &str) -> Vec<Block<'_>> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut offset = 0;
    let mut code = None;
    for line in text.split_inclusive('\n') {
        let next = offset + line.len();
        if let Some(suffix) = line.trim().strip_prefix("```") {
            if let Some(lang) = code {
                if suffix.is_empty() {
                    out.push(Block::Code {
                        lang,
                        text: &text[start..offset],
                    });
                    start = next;
                    code = None;
                }
            } else if !suffix.contains('`') {
                if offset > start {
                    out.push(Block::Text(&text[start..offset]));
                }
                code = Some(suffix.trim());
                start = next;
            }
        }
        offset = next;
    }
    if let Some(lang) = code {
        out.push(Block::Code {
            lang,
            text: &text[start..],
        });
    } else if start < text.len() {
        out.push(Block::Text(&text[start..]));
    }
    out
}

fn selectable(ui: &mut Ui, text: &str, mono: bool) {
    let rt = RichText::new(text);
    ui.add(
        Label::new(if mono { rt.monospace() } else { rt })
            .wrap()
            .selectable(true),
    );
}

fn copy(ui: &mut Ui, label: &str, value: &str) {
    if ui.small_button(label).clicked() {
        ui.ctx().copy_text(value.to_owned());
    }
}

fn rendered(ui: &mut Ui, text: &str) {
    for block in blocks(text) {
        match block {
            Block::Text(text) if !text.trim().is_empty() => selectable(ui, text.trim_end(), false),
            Block::Text(_) => {}
            Block::Code { lang, text } => {
                frame(RAISED).show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(if lang.is_empty() { "Код" } else { lang })
                                .monospace()
                                .color(ACCENT),
                        );
                        copy(ui, "Копировать код", text);
                    });
                    selectable(ui, text, true);
                });
            }
        }
    }
}

pub(super) fn frame(fill: egui::Color32) -> Frame {
    Frame::new()
        .fill(fill)
        .stroke(egui::Stroke::new(1.0_f32, BORDER))
        .corner_radius(10)
        .inner_margin(12)
}

pub(super) fn user(ui: &mut Ui, text: &str) {
    frame(RAISED)
        .stroke(egui::Stroke::new(
            1.0_f32,
            egui::Color32::from_rgb(42, 58, 75),
        ))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            heading(ui, "ВЫ", ACCENT, text);
            rendered(ui, text);
        });
}

fn heading(ui: &mut Ui, name: &str, color: egui::Color32, content: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(name).strong().small().color(color));
        if !content.is_empty() {
            copy(ui, "Копировать", content);
        }
    });
}

pub(super) fn assistant(ui: &mut Ui, content: &str, reasoning: &str, live: bool, step: &Step) {
    frame(CARD).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        heading(ui, "QWEN4", INK, content);
        if !reasoning.is_empty() {
            CollapsingHeader::new(RichText::new("Рассуждение · <think>").color(MUTED))
                .id_salt("reasoning")
                .default_open(live && content.is_empty())
                .show(ui, |ui| {
                    copy(ui, "Копировать рассуждение", reasoning);
                    selectable(ui, reasoning, false);
                });
        }
        if !content.is_empty() {
            rendered(ui, content);
        }
        if content.is_empty() && reasoning.is_empty() && step.tools.is_empty() {
            if live {
                ui.spinner();
            } else {
                ui.label(RichText::new("Пустой ответ").color(MUTED));
            }
        }
    });
}

pub(super) fn tool(
    ui: &mut Ui,
    card: &ToolCard,
    id: CallId,
    waiting: bool,
    running: bool,
    workspace: &str,
) -> Option<bool> {
    let mut decision = None;
    frame(CARD).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let (status, color) = match &card.outcome {
            Some(Outcome::Completed(_)) => ("выполнено", super::OK),
            Some(Outcome::Failed(_)) => ("ошибка", WARN),
            Some(Outcome::Rejected) => ("отклонено", MUTED),
            Some(Outcome::Cancelled) => ("остановлено", MUTED),
            None if waiting => ("нужно разрешение", WARN),
            None if running => ("выполняется", ACCENT),
            None => ("в очереди", MUTED),
        };
        CollapsingHeader::new(RichText::new(format!("{}  ·  {status}", card.call.name)).monospace().color(color))
            .id_salt((id.step, id.index)).open(waiting.then_some(true)).show(ui, |ui| {
                let args = serde_json::to_string_pretty(&card.call.arguments).unwrap_or_default();
                selectable(ui, &args, true);
                if waiting {
                    ui.label(RichText::new(format!("Рабочая папка: {workspace}")).small().color(MUTED));
                    if card.call.name == "run_command" {
                        ui.label(RichText::new("Команда выполняется с правами пользователя. Рабочая папка не ограничивает её доступ.").color(WARN));
                    }
                }
                if let Some(outcome) = &card.outcome {
                    ui.add_space(4.0);
                    copy(ui, "Копировать результат", outcome.model_text());
                    selectable(ui, outcome.model_text(), true);
                }
            });
        if waiting {
            ui.horizontal(|ui| {
                if ui.button(RichText::new("Разрешить").strong()).clicked() { decision = Some(true); }
                if ui.button("Отклонить").clicked() { decision = Some(false); }
            });
        }
    });
    decision
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn code_copy_contains_only_the_code_and_supports_streamed_fences() {
        let text = "Пример:\n```rust\nfn main() {}\n```\nДругой:\n```text\nещё идёт";
        assert_eq!(
            blocks(text),
            [
                Block::Text("Пример:\n"),
                Block::Code {
                    lang: "rust",
                    text: "fn main() {}\n"
                },
                Block::Text("Другой:\n"),
                Block::Code {
                    lang: "text",
                    text: "ещё идёт"
                }
            ]
        );
    }
}
