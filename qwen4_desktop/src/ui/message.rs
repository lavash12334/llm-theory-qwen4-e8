use super::{ACCENT, BORDER, CARD, INK, MUTED, RAISED, WARN};
use crate::{
    chat::{Outcome, Step, ToolCard},
    worker::CallId,
};
use eframe::egui::{
    self, CollapsingHeader, Color32, FontFamily, FontId, Frame, Label, RichText, Stroke, TextFormat,
    Ui, text::LayoutJob,
};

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpanKind {
    Normal,
    Bold,
    Italic,
    BoldItalic,
    Code,
}

enum InlinePart<'a> {
    Styled(&'a str, SpanKind),
    Link { label: &'a str, url: &'a str },
}

fn parse_inline<'a>(text: &'a str) -> Vec<InlinePart<'a>> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut plain_start = 0;

    let flush_plain = |out: &mut Vec<InlinePart<'a>>, start: usize, end: usize| {
        if end > start {
            out.push(InlinePart::Styled(&text[start..end], SpanKind::Normal));
        }
    };

    while i < bytes.len() {
        // [label](url)
        if bytes[i] == b'['
            && let Some(close_bracket) = text[i + 1..].find(']')
        {
            let label_end = i + 1 + close_bracket;
            if text[label_end + 1..].starts_with('(')
                && let Some(close_paren) = text[label_end + 2..].find(')')
            {
                let url_start = label_end + 2;
                let url_end = url_start + close_paren;
                let url = text[url_start..url_end].trim();
                if url.starts_with("http://") || url.starts_with("https://") {
                    flush_plain(&mut out, plain_start, i);
                    out.push(InlinePart::Link {
                        label: &text[i + 1..label_end],
                        url,
                    });
                    i = url_end + 1;
                    plain_start = i;
                    continue;
                }
            }
        }

        // `inline code`
        if bytes[i] == b'`'
            && let Some(end_rel) = text[i + 1..].find('`')
        {
            flush_plain(&mut out, plain_start, i);
            out.push(InlinePart::Styled(&text[i + 1..i + 1 + end_rel], SpanKind::Code));
            i = i + 1 + end_rel + 1;
            plain_start = i;
            continue;
        }

        // ***bold italic***
        if text[i..].starts_with("***")
            && let Some(end_rel) = text[i + 3..].find("***")
            && end_rel > 0
        {
            flush_plain(&mut out, plain_start, i);
            out.push(InlinePart::Styled(
                &text[i + 3..i + 3 + end_rel],
                SpanKind::BoldItalic,
            ));
            i = i + 3 + end_rel + 3;
            plain_start = i;
            continue;
        }

        // **bold** or __bold__
        if (text[i..].starts_with("**") || text[i..].starts_with("__"))
            && let delim = &text[i..i + 2]
            && let Some(end_rel) = text[i + 2..].find(delim)
            && end_rel > 0
        {
            flush_plain(&mut out, plain_start, i);
            out.push(InlinePart::Styled(&text[i + 2..i + 2 + end_rel], SpanKind::Bold));
            i = i + 2 + end_rel + 2;
            plain_start = i;
            continue;
        }

        // *italic* (single star, not preceded/followed by space at start)
        if bytes[i] == b'*'
            && !text[i + 1..].starts_with('*')
            && !text[i + 1..].starts_with(' ')
            && let Some(end_rel) = text[i + 1..].find('*')
            && end_rel > 0
        {
            flush_plain(&mut out, plain_start, i);
            out.push(InlinePart::Styled(&text[i + 1..i + 1 + end_rel], SpanKind::Italic));
            i = i + 1 + end_rel + 1;
            plain_start = i;
            continue;
        }

        let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
        i += ch_len;
    }

    flush_plain(&mut out, plain_start, bytes.len());
    out
}

fn append_styled(job: &mut LayoutJob, text: &str, kind: SpanKind, size: f32, color: Color32) {
    let mut format = TextFormat {
        font_id: FontId::new(
            if kind == SpanKind::Code { size - 1.0 } else { size },
            if kind == SpanKind::Code {
                FontFamily::Monospace
            } else {
                FontFamily::Proportional
            },
        ),
        color,
        ..Default::default()
    };
    match kind {
        SpanKind::Normal => {}
        SpanKind::Bold => {
            // Slight brightness lift + stroke-like crispness in egui
            format.color = INK;
            format.extra_letter_spacing = 0.25;
        }
        SpanKind::Italic => {
            format.italics = true;
        }
        SpanKind::BoldItalic => {
            format.color = INK;
            format.italics = true;
            format.extra_letter_spacing = 0.25;
        }
        SpanKind::Code => {
            format.color = ACCENT;
            format.background = Color32::from_rgb(30, 35, 44);
        }
    }
    job.append(text, 0.0, format);
}

fn render_inline(ui: &mut Ui, text: &str, size: f32, color: Color32) {
    let parts = parse_inline(text);
    let has_links = parts.iter().any(|p| matches!(p, InlinePart::Link { .. }));

    if !has_links {
        let mut job = LayoutJob::default();
        for part in parts {
            if let InlinePart::Styled(s, kind) = part {
                append_styled(&mut job, s, kind, size, color);
            }
        }
        ui.add(Label::new(job).wrap().selectable(true));
        return;
    }

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        let mut job = LayoutJob::default();
        let flush_job = |ui: &mut Ui, job: &mut LayoutJob| {
            if !job.is_empty() {
                let taken = std::mem::take(job);
                ui.add(Label::new(taken).wrap().selectable(true));
            }
        };
        for part in parts {
            match part {
                InlinePart::Styled(s, kind) => append_styled(&mut job, s, kind, size, color),
                InlinePart::Link { label, url } => {
                    flush_job(ui, &mut job);
                    ui.hyperlink_to(RichText::new(label).size(size).color(ACCENT), url)
                        .on_hover_text(url);
                }
            }
        }
        flush_job(ui, &mut job);
    });
}

fn is_table_row(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('|') && t.ends_with('|') && t.matches('|').count() >= 2
}

fn is_table_sep(line: &str) -> bool {
    let t = line.trim();
    is_table_row(t)
        && t.trim_matches('|')
            .split('|')
            .all(|cell| {
                let c = cell.trim().trim_matches(':');
                !c.is_empty() && c.chars().all(|ch| ch == '-')
            })
}

fn split_table_cells(line: &str) -> Vec<&str> {
    line.trim()
        .trim_start_matches('|')
        .trim_end_matches('|')
        .split('|')
        .map(str::trim)
        .collect()
}

fn parse_list_prefix(line: &str) -> Option<(usize, String, &str)> {
    let indent = line.len() - line.trim_start_matches(' ').len();
    let trimmed = &line[indent..];
    for marker in ["- ", "* ", "• "] {
        if let Some(rest) = trimmed.strip_prefix(marker) {
            return Some((indent / 2, "•".to_owned(), rest));
        }
    }
    let digits = trimmed
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if digits > 0 && digits <= 3 && trimmed[digits..].starts_with(". ") {
        return Some((
            indent / 2,
            format!("{}.", &trimmed[..digits]),
            &trimmed[digits + 2..],
        ));
    }
    None
}

fn render_markdown_text(ui: &mut Ui, text: &str) {
    let lines: Vec<&str> = text.lines().collect();
    let mut idx = 0;

    while idx < lines.len() {
        let line = lines[idx];
        let trimmed = line.trim();

        if trimmed.is_empty() {
            ui.add_space(4.0);
            idx += 1;
            continue;
        }

        // Horizontal rule
        if matches!(trimmed, "---" | "***" | "___") {
            ui.add_space(3.0);
            ui.separator();
            ui.add_space(3.0);
            idx += 1;
            continue;
        }

        // Headings
        if let Some(rest) = trimmed.strip_prefix("#### ") {
            ui.add_space(4.0);
            render_inline(ui, rest, 15.0, INK);
            idx += 1;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("### ") {
            ui.add_space(6.0);
            render_inline(ui, rest, 16.5, INK);
            idx += 1;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("## ") {
            ui.add_space(8.0);
            render_inline(ui, rest, 18.0, INK);
            idx += 1;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("# ") {
            ui.add_space(10.0);
            render_inline(ui, rest, 20.0, INK);
            idx += 1;
            continue;
        }

        // Markdown table
        if idx + 1 < lines.len() && is_table_row(trimmed) && is_table_sep(lines[idx + 1]) {
            let headers = split_table_cells(trimmed);
            idx += 2;
            let mut rows = Vec::new();
            while idx < lines.len() && is_table_row(lines[idx]) {
                rows.push(split_table_cells(lines[idx]));
                idx += 1;
            }
            ui.add_space(4.0);
            Frame::new()
                .fill(RAISED)
                .stroke(Stroke::new(1.0_f32, BORDER))
                .corner_radius(6)
                .inner_margin(8)
                .show(ui, |ui| {
                    egui::Grid::new(ui.id().with(("md_table", idx)))
                        .striped(true)
                        .spacing([14.0, 6.0])
                        .show(ui, |ui| {
                            for h in &headers {
                                render_inline(ui, h, 14.0, INK);
                            }
                            ui.end_row();
                            for row in &rows {
                                for cell in row {
                                    render_inline(ui, cell, 13.5, Color32::from_rgb(212, 218, 226));
                                }
                                ui.end_row();
                            }
                        });
                });
            ui.add_space(4.0);
            continue;
        }

        // Blockquote
        if trimmed.starts_with('>') {
            let mut quote_lines = Vec::new();
            while idx < lines.len() && lines[idx].trim().starts_with('>') {
                let q = lines[idx].trim().trim_start_matches('>').trim_start();
                quote_lines.push(q);
                idx += 1;
            }
            Frame::new()
                .fill(Color32::from_rgb(22, 26, 33))
                .stroke(Stroke::new(1.0_f32, BORDER))
                .corner_radius(6)
                .inner_margin(egui::Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    for q in quote_lines {
                        if !q.is_empty() {
                            render_inline(ui, q, 14.0, MUTED);
                        }
                    }
                });
            continue;
        }

        // List item
        if let Some((depth, bullet, rest)) = parse_list_prefix(line) {
            ui.horizontal(|ui| {
                ui.add_space(8.0 + (depth as f32) * 14.0);
                ui.label(RichText::new(bullet).size(14.5).color(ACCENT));
                ui.vertical(|ui| {
                    render_inline(ui, rest, 14.5, INK);
                });
            });
            idx += 1;
            continue;
        }

        // Normal paragraph line
        render_inline(ui, line, 14.5, INK);
        idx += 1;
    }
}

fn selectable(ui: &mut Ui, text: &str, mono: bool) {
    let rt = RichText::new(text).size(if mono { 13.0 } else { 14.5 });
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
            Block::Text(text) if !text.trim().is_empty() => render_markdown_text(ui, text.trim_end()),
            Block::Text(_) => {}
            Block::Code { lang, text } => {
                ui.add_space(4.0);
                frame(RAISED).show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(if lang.is_empty() { "Код" } else { lang })
                                .monospace()
                                .small()
                                .color(ACCENT),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            copy(ui, "Копировать код", text);
                        });
                    });
                    ui.separator();
                    selectable(ui, text, true);
                });
                ui.add_space(4.0);
            }
        }
    }
}

pub(super) fn frame(fill: egui::Color32) -> Frame {
    Frame::new()
        .fill(fill)
        .stroke(egui::Stroke::new(1.0_f32, BORDER))
        .corner_radius(10)
        .inner_margin(14)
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
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                copy(ui, "Копировать", content);
            });
        }
    });
}

pub(super) fn assistant(ui: &mut Ui, content: &str, reasoning: &str, live: bool, step: &Step) {
    if !live && content.is_empty() && reasoning.is_empty() && !step.tools.is_empty() {
        return;
    }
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
            ui.add_space(2.0);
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
        CollapsingHeader::new(
            RichText::new(format!("{}  ·  {status}", card.call.name))
                .monospace()
                .color(color),
        )
        .id_salt((id.step, id.index))
        .open(waiting.then_some(true))
        .show(ui, |ui| {
            let args = serde_json::to_string_pretty(&card.call.arguments).unwrap_or_default();
            selectable(ui, &args, true);
            if waiting {
                ui.label(
                    RichText::new(format!("Рабочая папка: {workspace}"))
                        .small()
                        .color(MUTED),
                );
                if card.call.name == "run_command" {
                    ui.label(
                        RichText::new(
                            "Команда выполняется с правами пользователя. Рабочая папка не ограничивает её доступ.",
                        )
                        .color(WARN),
                    );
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
                if ui.button(RichText::new("Разрешить").strong()).clicked() {
                    decision = Some(true);
                }
                if ui.button("Отклонить").clicked() {
                    decision = Some(false);
                }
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

    #[test]
    fn inline_parser_handles_bold_code_and_links() {
        let parts = parse_inline("**Курс:** `82.79` [cbr.ru](https://cbr.ru/currency_base/daily/)");
        assert_eq!(parts.len(), 5);
        assert!(matches!(parts[0], InlinePart::Styled("Курс:", SpanKind::Bold)));
        assert!(matches!(parts[2], InlinePart::Styled("82.79", SpanKind::Code)));
        assert!(matches!(
            parts[4],
            InlinePart::Link {
                label: "cbr.ru",
                url: "https://cbr.ru/currency_base/daily/"
            }
        ));
    }
}
