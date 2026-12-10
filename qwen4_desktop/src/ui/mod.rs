mod message;

use crate::{
    assets::Assets,
    chat::{Chat, MAX_ANSWER, Step, Turn},
    encoding::Effort,
    engine::{EngineConfig, Window},
    storage::{History, Store, data_dir},
    tools::Decision,
    worker::{Approval, CallId, EngineState, Event, Job, Metrics, Worker},
};
use anyhow::{Context as _, Result, ensure};
use eframe::egui::{
    self, Align, Color32, ComboBox, Context, DragValue, Frame, Id, Key, Label, Modifiers, RichText,
    ScrollArea, Stroke, TextEdit, Ui,
};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

const PAGE: Color32 = Color32::from_rgb(5, 5, 5);
const CARD: Color32 = Color32::from_rgb(11, 11, 11);
const RAISED: Color32 = Color32::from_rgb(20, 20, 20);
const BORDER: Color32 = Color32::from_rgb(39, 39, 39);
const INK: Color32 = Color32::from_rgb(242, 242, 242);
const MUTED: Color32 = Color32::from_rgb(166, 166, 166);
const ACCENT: Color32 = Color32::from_rgb(96, 165, 250);
const OK: Color32 = Color32::from_rgb(76, 195, 138);
const WARN: Color32 = Color32::from_rgb(229, 169, 76);
const ERROR: Color32 = Color32::from_rgb(229, 72, 77);
const SAVE_DELAY: Duration = Duration::from_millis(300);

struct Active {
    cancel: Arc<AtomicBool>,
    approvals: mpsc::Sender<Approval>,
    waiting: Option<CallId>,
    executing: Option<CallId>,
}

pub(crate) struct Desktop {
    history: History,
    store: Option<Store>,
    store_issue: Option<String>,
    dirty: Option<Instant>,
    default_workspace: Option<PathBuf>,
    assets: Assets,
    worker: Worker,
    engine: EngineState,
    active: Option<Active>,
    focus_card: Option<CallId>,
    follow_after_approval: bool,
    live: Step,
    draft: String,
    seed: String,
    workspace: String,
    auto_edits: bool,
    stats: Metrics,
    budget: Option<(usize, usize, usize)>,
    notice: Option<(String, bool)>,
    folder_picker: Option<mpsc::Receiver<Option<PathBuf>>>,
}

impl Desktop {
    pub(crate) fn new(ctx: &Context) -> Self {
        set_theme(ctx);
        let dir = data_dir();
        let (history, store, store_issue) = match dir.as_deref() {
            Some(dir) => match Store::in_dir(dir).and_then(|store| Ok((store.load()?, store))) {
                Ok((history, store)) => (history, Some(store), None),
                Err(err) => (
                    History::default(),
                    None,
                    Some(format!(
                        "{err:#}. Сохранение отключено; исходный файл не перезаписывается."
                    )),
                ),
            },
            None => (
                History::default(),
                None,
                Some("Нет папки данных: сохранение чатов отключено.".into()),
            ),
        };
        let seed = history
            .settings
            .sampling
            .seed
            .map(|n| n.to_string())
            .unwrap_or_default();
        let workspace = history
            .settings
            .workspace
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        let repaint = ctx.clone();
        let mut app = Self {
            history,
            store,
            store_issue,
            dirty: None,
            default_workspace: dir.map(|dir| dir.join("workspace")),
            assets: Assets::discover(),
            worker: Worker::new(move || repaint.request_repaint()),
            engine: EngineState::Idle,
            active: None,
            focus_card: None,
            follow_after_approval: false,
            live: Step::default(),
            draft: String::new(),
            seed,
            workspace,
            auto_edits: false,
            stats: Metrics::default(),
            budget: None,
            notice: None,
            folder_picker: None,
        };
        app.pick_existing_model();
        app
    }

    fn pick_existing_model(&mut self) {
        if self
            .history
            .settings
            .model
            .as_ref()
            .is_none_or(|m| !self.assets.models.contains(m))
        {
            self.history.settings.model = self.assets.models.first().cloned();
        }
    }

    fn mark_dirty(&mut self) {
        self.dirty = Some(Instant::now());
    }

    fn save(&mut self) {
        self.dirty = None;
        if let Some(store) = &self.store {
            self.store_issue = store
                .save(&self.history)
                .err()
                .map(|err| format!("Не удалось сохранить чаты: {err:#}"));
        }
    }

    fn locked(&self) -> bool {
        self.active.is_some() || self.engine == EngineState::Unloading
    }

    fn change_chat(&mut self, index: usize) {
        self.history.active = index;
        self.live = Step::default();
        self.draft.clear();
        self.notice = None;
        self.budget = None;
        self.auto_edits = false;
        self.mark_dirty();
    }

    fn assets_ready(&self) -> bool {
        self.assets.engine.is_some()
            && self
                .history
                .settings
                .model
                .as_ref()
                .and_then(|path| self.assets.tokenizer(path))
                .is_some()
    }

    fn submit(&mut self) -> Result<()> {
        ensure!(
            !self.locked() && !self.draft.trim().is_empty(),
            "Нет сообщения для отправки"
        );
        let mut settings = self.history.settings.clone();
        ensure!(
            !settings.tools || settings.window != Window::C512,
            "Инструменты требуют окно 32k или больше"
        );
        settings.sampling.seed = seed(&self.seed)?;
        let engine = self
            .assets
            .engine
            .clone()
            .context("Не найден qwen4_e8_engine.exe")?;
        let model = settings.model.clone().context("Не найдена модель E8")?;
        let tokenizer = self
            .assets
            .tokenizer(&model)
            .context("Не найден tokenizer.json")?;
        let workspace = match (&settings.workspace, &self.default_workspace) {
            (Some(path), _) => path.clone(),
            (None, Some(path)) if settings.tools => {
                std::fs::create_dir_all(path)
                    .context("Не удалось создать рабочую папку инструментов")?;
                path.clone()
            }
            _ => PathBuf::new(),
        };
        let turn = Turn {
            user: self.draft.trim().into(),
            steps: Vec::new(),
        };
        let mut chat = self.history.chats[self.history.active].clone();
        chat.turns.push(turn.clone());
        let config = EngineConfig {
            executable: engine,
            model,
            window: settings.window,
        };
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.worker.submit(Job {
            chat,
            settings,
            config,
            tokenizer,
            workspace,
            auto_edits: self.auto_edits,
            cancel: Arc::clone(&cancel),
            approvals: rx,
        })?;
        self.active = Some(Active {
            cancel,
            approvals: tx,
            waiting: None,
            executing: None,
        });
        self.history.chats[self.history.active].turns.push(turn);
        self.draft.clear();
        self.live = Step::default();
        self.notice = None;
        self.budget = None;
        self.stats.tokens = 0;
        self.stats.speed = None;
        self.mark_dirty();
        Ok(())
    }

    fn stop(&mut self) {
        if let Some(active) = &mut self.active {
            active.cancel.store(true, Ordering::Relaxed);
            active.waiting = None;
        }
    }

    fn unload(&mut self) {
        self.stop();
        self.engine = EngineState::Unloading;
        if let Err(err) = self.worker.unload() {
            self.engine = EngineState::Idle;
            self.notice = Some((err.to_string(), true));
        }
    }

    fn events(&mut self) {
        while let Ok(event) = self.worker.events.try_recv() {
            match event {
                Event::Engine(state) => {
                    self.engine = state;
                    if state == EngineState::Idle {
                        self.stats.prefix_reused = None;
                    }
                }
                Event::Plan {
                    prompt,
                    answer,
                    dropped,
                } => self.budget = Some((prompt, answer, dropped)),
                Event::Delta {
                    reasoning,
                    content,
                    tokens,
                    speed,
                } => {
                    self.live.reasoning.push_str(&reasoning);
                    self.live.content.push_str(&content);
                    self.stats.tokens = tokens;
                    self.stats.speed = speed;
                }
                Event::Stats(stats) => self.stats = stats,
                Event::Append(step) => {
                    if let Some(turn) = self.history.chats[self.history.active].turns.last_mut() {
                        turn.steps.push(step);
                    }
                    self.live = Step::default();
                    self.mark_dirty();
                }
                Event::Await(id) => {
                    if let Some(active) = &mut self.active
                        && !active.cancel.load(Ordering::Relaxed)
                    {
                        active.waiting = Some(id);
                        self.focus_card = Some(id);
                    }
                }
                Event::Executing(id) => {
                    if let Some(active) = &mut self.active {
                        active.waiting = None;
                        active.executing = Some(id);
                    }
                }
                Event::ToolResult(id, result) => {
                    if let Some(active) = &mut self.active {
                        active.waiting = None;
                        active.executing = None;
                    }
                    if let Some(card) = self.history.chats[self.history.active]
                        .turns
                        .last_mut()
                        .and_then(|t| t.steps.get_mut(id.step))
                        .and_then(|step| step.tools.get_mut(id.index))
                    {
                        card.outcome = Some(result);
                    }
                    self.mark_dirty();
                }
                Event::Finished { notice, error } => {
                    self.settle_turn();
                    self.notice = notice.map(|notice| (notice, error));
                }
                Event::Issue(issue) => self.notice = Some((issue, true)),
            }
        }
    }

    fn settle_turn(&mut self) {
        let chat = &mut self.history.chats[self.history.active];
        if let Some(turn) = chat.turns.last_mut()
            && (!self.live.content.is_empty() || !self.live.reasoning.is_empty())
        {
            turn.steps.push(std::mem::take(&mut self.live));
        }
        chat.cancel_pending_tools();
        self.active = None;
        self.focus_card = None;
        self.follow_after_approval = false;
        self.mark_dirty();
    }

    fn sidebar(&mut self, ctx: &Context) {
        egui::SidePanel::left("sidebar")
            .exact_width(280.0)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(PAGE)
                    .inner_margin(14)
                    .stroke(Stroke::new(1.0_f32, BORDER)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(" Q4 ")
                            .monospace()
                            .strong()
                            .size(20.0)
                            .color(ACCENT)
                            .background_color(RAISED),
                    );
                    ui.vertical(|ui| {
                        ui.label(RichText::new("Qwen4 Local Studio").strong().size(16.0));
                        ui.label(RichText::new("ДЕСКТОП  /  E8 · V5").size(10.0).color(MUTED));
                    });
                });
                ui.separator();
                let locked = self.locked();
                if ui
                    .add_enabled(
                        !locked,
                        egui::Button::new(RichText::new("＋ Новый чат").strong())
                            .min_size(egui::vec2(ui.available_width(), 32.0)),
                    )
                    .clicked()
                {
                    self.history.chats.push(Chat::default());
                    self.change_chat(self.history.chats.len() - 1);
                }
                ui.add_space(5.0);
                ScrollArea::vertical()
                    .id_salt("settings-scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        caption(ui, "ДВИЖОК");
                        ui.add_enabled_ui(!locked, |ui| self.settings(ui));
                        if ui
                            .add_enabled(
                                self.engine != EngineState::Unloading
                                    && (self.active.is_some() || self.engine == EngineState::Ready),
                                egui::Button::new("Выгрузить модель"),
                            )
                            .clicked()
                        {
                            self.unload();
                        }
                        if !self.assets_ready()
                            && ui
                                .add_enabled(!locked, egui::Button::new("Пересканировать ресурсы"))
                                .clicked()
                        {
                            self.assets = Assets::discover();
                            self.pick_existing_model();
                            self.mark_dirty();
                        }
                        ui.separator();
                        caption(ui, "СОХРАНЁННЫЕ ЧАТЫ");
                        let mut picked = None;
                        for (index, chat) in self.history.chats.iter().enumerate().rev() {
                            let title = chat.title();
                            if ui
                                .add_enabled(
                                    !locked,
                                    egui::Button::selectable(self.history.active == index, &title)
                                        .wrap_mode(egui::TextWrapMode::Truncate),
                                )
                                .on_hover_text(title)
                                .clicked()
                            {
                                picked = Some(index);
                            }
                        }
                        if let Some(index) = picked
                            && index != self.history.active
                        {
                            self.change_chat(index);
                        }
                    });
            });
    }

    fn settings(&mut self, ui: &mut Ui) {
        let settings = &mut self.history.settings;
        let mut changed = false;
        let mut reload = false;
        label(ui, "Модель");
        ComboBox::from_id_salt("model")
            .width(ui.available_width())
            .selected_text(settings.model.as_deref().map_or("Не найдена", model_name))
            .show_ui(ui, |ui| {
                for path in &self.assets.models {
                    reload |= ui
                        .selectable_value(&mut settings.model, Some(path.clone()), model_name(path))
                        .on_hover_text(path.display().to_string())
                        .changed();
                }
            });
        label(ui, "Окно контекста");
        reload |= combo(
            ui,
            "window",
            &mut settings.window,
            &Window::ALL,
            Window::label,
        );
        if settings.window == Window::C1m {
            ui.label(
                RichText::new("1M — экспериментальный QSA без MTP (6 ГиБ бюджета KV).")
                    .small()
                    .color(WARN),
            );
        }

        label(ui, "Рассуждения");
        changed |= combo(
            ui,
            "effort",
            &mut settings.effort,
            &Effort::ALL,
            Effort::label,
        );
        ui.add_space(6.0);
        changed |= ui
            .checkbox(&mut settings.tools, "Инструменты (Tools)")
            .changed();
        if !settings.tools {
            self.auto_edits = false;
        }
        if settings.tools && settings.window == Window::C512 {
            ui.label(
                RichText::new("Для инструментов нужно окно от 32k.")
                    .small()
                    .color(WARN),
            );
        }
        ui.add_enabled(
            settings.tools,
            egui::Checkbox::new(&mut self.auto_edits, "Авто-подтверждение"),
        )
        .on_hover_text(
            "Только write_file и edit_file в рабочей папке. Команды всегда требуют разрешения.",
        );
        ui.separator();

        egui::CollapsingHeader::new("Параметры генерации")
            .default_open(true)
            .show(ui, |ui| {
                changed |= control(
                    ui,
                    "max_new_tokens",
                    DragValue::new(&mut settings.max_new_tokens)
                        .range(1..=MAX_ANSWER)
                        .speed(32),
                );
                changed |= control(
                    ui,
                    "temperature",
                    DragValue::new(&mut settings.sampling.temperature)
                        .range(0.0..=2.0)
                        .speed(0.01)
                        .fixed_decimals(2),
                );
                let stochastic = settings.sampling.temperature > 0.0;
                ui.add_enabled_ui(stochastic, |ui| {
                    changed |= control(
                        ui,
                        "top_p",
                        DragValue::new(&mut settings.sampling.top_p)
                            .range(0.01..=1.0)
                            .speed(0.01)
                            .fixed_decimals(2),
                    );
                    changed |= control(
                        ui,
                        "repeat_penalty",
                        DragValue::new(&mut settings.sampling.repeat_penalty)
                            .range(1.0..=3.0)
                            .speed(0.01)
                            .fixed_decimals(2),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("seed").monospace());
                    if ui
                        .add(
                            TextEdit::singleline(&mut self.seed)
                                .hint_text("случайный")
                                .desired_width(ui.available_width())
                                .char_limit(24),
                        )
                        .changed()
                        && let Ok(value) = seed(&self.seed)
                    {
                        settings.sampling.seed = value;
                        changed = true;
                    }
                });
                if seed(&self.seed).is_err() {
                    ui.label(
                        RichText::new("seed: целое от 0 до 2⁶⁴−1")
                            .small()
                            .color(WARN),
                    );
                }
                if !stochastic {
                    ui.label(
                        RichText::new("При temperature = 0 используется greedy.")
                            .small()
                            .color(MUTED),
                    );
                }
            });

        let chat = &mut self.history.chats[self.history.active];
        egui::CollapsingHeader::new("Системный промпт").show(ui, |ui| {
            changed |= ui
                .add(
                    TextEdit::multiline(&mut chat.system_prompt)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY),
                )
                .changed();
        });
        egui::CollapsingHeader::new("Закреплённые факты").show(ui, |ui| {
            changed |= ui
                .add(
                    TextEdit::multiline(&mut chat.pinned_facts)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY)
                        .hint_text("Память этого чата"),
                )
                .changed();
        });
        caption(ui, "Рабочая папка");
        let default_ws = self
            .default_workspace
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        let mut open_picker = false;
        ui.horizontal(|ui| {
            let picking = self.folder_picker.is_some();
            if ui
                .add_enabled(!picking, egui::Button::new("Выбрать…"))
                .clicked()
            {
                open_picker = true;
            }
            if !self.workspace.trim().is_empty()
                && ui.small_button("Сброс").clicked()
            {
                self.workspace.clear();
                settings.workspace = None;
                self.auto_edits = false;
                changed = true;
            }
        });
        if ui
            .add(
                TextEdit::singleline(&mut self.workspace)
                    .hint_text(default_ws)
                    .desired_width(f32::INFINITY),
            )
            .changed()
        {
            settings.workspace = (!self.workspace.trim().is_empty())
                .then(|| PathBuf::from(self.workspace.trim()));
            self.auto_edits = false;
            changed = true;
        }
        ui.label(
            RichText::new("Абсолютный путь. Доступ к файлам ограничен этой папкой.")
                .small()
                .color(MUTED),
        );
        egui::CollapsingHeader::new("Совместимость").show(ui, |ui| {
            changed |= ui
                .checkbox(
                    &mut settings.legacy_tool_responses,
                    "Legacy <tool_response>",
                )
                .changed();
        });
        if changed || reload {
            self.mark_dirty();
        }
        if open_picker {
            self.open_folder_picker(ui.ctx());
        }
        if reload {
            self.budget = None;
            if self.engine == EngineState::Ready {
                self.unload();
            }
        }
    }

    fn header(&self, ctx: &Context) {
        egui::TopBottomPanel::top("header")
            .frame(Frame::new().fill(CARD).inner_margin(14))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(self.history.chats[self.history.active].title())
                            .strong()
                            .size(19.0),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new(format!("{} КОНТЕКСТ", self.history.settings.window.label()))
                            .monospace()
                            .small()
                            .color(MUTED),
                    );
                });
            });
    }

    fn composer(&mut self, ctx: &Context) {
        egui::TopBottomPanel::bottom("composer")
            .frame(Frame::new().fill(CARD).inner_margin(14))
            .show(ctx, |ui| {
                let draft = Id::new("qwen4-draft");
                let use_tools = self.history.settings.tools;
                let can_send = !self.locked()
                    && self.assets_ready()
                    && (!use_tools || self.history.settings.window != Window::C512)
                    && !self.draft.trim().is_empty()
                    && seed(&self.seed).is_ok();
                let keyboard = can_send
                    && ctx.memory(|mem| mem.has_focus(draft))
                    && ctx.input_mut(|i| i.consume_key(Modifiers::CTRL, Key::Enter));
                let entry = ScrollArea::vertical()
                    .id_salt("draft-scroll")
                    .max_height(128.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.add(
                            TextEdit::multiline(&mut self.draft)
                                .id(draft)
                                .desired_rows(2)
                                .desired_width(f32::INFINITY)
                                .hint_text("Сообщение для Qwen4…"),
                        )
                    })
                    .inner;
                ui.add_space(3.0);
                let mut send_clicked = false;
                ui.horizontal(|ui| {
                    if let Some(active) = &self.active {
                        let stopping = active.cancel.load(Ordering::Relaxed);
                        if ui
                            .add_enabled(
                                !stopping,
                                egui::Button::new(if stopping {
                                    "Остановка…"
                                } else {
                                    "Стоп"
                                }),
                            )
                            .clicked()
                        {
                            self.stop();
                        }
                    } else {
                        send_clicked = ui
                            .add_enabled(
                                can_send,
                                egui::Button::new(RichText::new("Отправить").strong()),
                            )
                            .clicked();
                    }
                    ui.label(RichText::new("Ctrl+Enter · отправить").small().color(MUTED));
                });
                if keyboard || send_clicked {
                    if let Err(err) = self.submit() {
                        self.notice = Some((format!("{err:#}"), true));
                    }
                    entry.request_focus();
                }
                ui.separator();
                self.status(ui);
            });
    }

    fn status(&self, ui: &mut Ui) {
        let (state, color) = match self.engine {
            EngineState::Idle if !self.assets_ready() => ("Нет ресурсов", WARN),
            EngineState::Idle => ("Модель выгружена", MUTED),
            EngineState::Loading => ("Загрузка модели / prefill…", ACCENT),
            EngineState::Running => ("Генерация…", ACCENT),
            EngineState::Ready => ("Модель загружена", OK),
            EngineState::Unloading => ("Выгрузка…", ACCENT),
        };
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("● {state}")).small().color(color));
            let speed = self
                .stats
                .speed
                .map(|s| format!("{s:.1}"))
                .unwrap_or_else(|| "—".into());
            let prefix = self
                .stats
                .prefix_reused
                .map(|n| n.to_string())
                .unwrap_or_else(|| "—".into());
            ui.label(
                RichText::new(format!(" |  {speed} tok/s   |   prefix_reused: {prefix}"))
                    .monospace()
                    .small()
                    .color(MUTED),
            );
            if self.stats.tokens > 0 {
                ui.label(
                    RichText::new(format!("· {} сген.", self.stats.tokens))
                        .small()
                        .color(MUTED),
                );
            }
            if let Some((prompt, answer, dropped)) = self.budget {
                let tip = if dropped == 0 {
                    String::new()
                } else {
                    format!(" · вне окна: {dropped}")
                };
                ui.label(
                    RichText::new(format!("· {prompt} + {answer} ток.{tip}"))
                        .small()
                        .color(MUTED),
                );
            }
            if let Some(active) = &self.active {
                let phase = if active.waiting.is_some() {
                    "Ждёт подтверждения"
                } else if active.executing.is_some() {
                    "Выполняется инструмент"
                } else {
                    ""
                };
                if !phase.is_empty() {
                    ui.label(RichText::new(phase).small().color(WARN));
                }
            }
        });
    }

    fn feed(&mut self, ctx: &Context) {
        let focus_card = self.focus_card.take();
        let active_status = self.active.as_ref().map(|a| (a.waiting, a.executing));
        let waiting = active_status.is_some_and(|(waiting, _)| waiting.is_some());
        let resume_scroll = self.follow_after_approval
            && active_status == Some((None, None))
            && (!self.live.content.is_empty() || !self.live.reasoning.is_empty());
        if resume_scroll {
            self.follow_after_approval = false;
        }
        let workspace = self
            .history
            .settings
            .workspace
            .as_deref()
            .or(self.default_workspace.as_deref())
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "не настроена".into());
        let mut decision = None;
        egui::CentralPanel::default().frame(Frame::new().fill(PAGE).inner_margin(12)).show(ctx, |ui| {
            ScrollArea::vertical().id_salt(("feed", self.history.active)).stick_to_bottom(!waiting).auto_shrink([false, false]).show(ui, |ui| {
                let turns = &self.history.chats[self.history.active].turns;
                let column = ui.available_width().min(1050.0);
                ui.vertical_centered(|ui| {
                    ui.allocate_ui_with_layout(egui::vec2(column, 0.0), egui::Layout::top_down(Align::Min), |ui| {
                        ui.set_width(column);
                        if turns.is_empty() {
                            ui.add_space(24.0);
                            ui.label(RichText::new("Твой локальный чат").size(27.0).strong());
                            ui.label(RichText::new("Qwen4 E8 · потоковый ответ · Prefix KV Cache").color(MUTED));
                            ui.add_space(10.0);
                            ui.label("Напиши сообщение, чтобы загрузить модель и начать диалог.");
                        }
                        if !self.assets_ready() {
                            ui.add(Label::new(RichText::new("Не найдены движок, tokenizer.json или модель. Размести их рядом с приложением или в C:\\LLM_theory, затем пересканируй ресурсы.").color(WARN)).wrap());
                        }
                        for (turn_idx, turn) in turns.iter().enumerate() {
                            ui.push_id(turn_idx, |ui| {
                                ui.add_space(6.0);
                                message::user(ui, &turn.user);
                                for (step_idx, step) in turn.steps.iter().enumerate() {
                                    ui.push_id(step_idx, |ui| {
                                        ui.add_space(6.0);
                                        message::assistant(ui, &step.content, &step.reasoning, false, step);
                                        for (index, card) in step.tools.iter().enumerate() {
                                            let id = CallId { step: step_idx, index };
                                            let current = turn_idx + 1 == turns.len();
                                            let waiting = current && active_status.is_some_and(|s| s.0 == Some(id));
                                            let executing = current && active_status.is_some_and(|s| s.1 == Some(id));
                                            if let Some(allow) = message::tool(ui, card, id, waiting, executing, &workspace) {
                                                decision = Some(Approval { id, decision: if allow { Decision::Allow } else { Decision::Reject } });
                                            }
                                            if waiting && focus_card == Some(id) { ui.scroll_to_cursor(Some(Align::Center)); }
                                        }
                                    });
                                }
                            });
                        }
                        if active_status == Some((None, None)) {
                            ui.add_space(6.0);
                            ui.push_id("live", |ui| message::assistant(ui, &self.live.content, &self.live.reasoning, true, &self.live));
                        }
                        if let Some((text, error)) = &self.notice { notice(ui, text, if *error { ERROR } else { WARN }); }
                        if let Some(text) = &self.store_issue { notice(ui, text, WARN); }
                        ui.add_space(8.0);
                        if resume_scroll {
                            ui.scroll_to_cursor_animation(Some(Align::Max), egui::style::ScrollAnimation::none());
                        }
                    });
                });
            });
        });
        if let Some(active) = &mut self.active
            && let Some(decision) = decision
            && active.waiting == Some(decision.id)
            && active.approvals.send(decision).is_ok()
        {
            active.waiting = None;
            self.follow_after_approval = true;
        }
    }
    fn open_folder_picker(&mut self, ctx: &Context) {
        if self.folder_picker.is_some() {
            return;
        }
        let initial = (!self.workspace.trim().is_empty())
            .then(|| self.workspace.trim().to_owned())
            .or_else(|| {
                self.default_workspace
                    .as_ref()
                    .map(|p| p.display().to_string())
            });
        let (tx, rx) = mpsc::channel();
        self.folder_picker = Some(rx);
        let repaint = ctx.clone();
        std::thread::spawn(move || {
            let picked = pick_windows_folder(initial.as_deref());
            let _ = tx.send(picked);
            repaint.request_repaint();
        });
    }

    fn poll_folder_picker(&mut self) {
        let Some(rx) = &self.folder_picker else {
            return;
        };
        match rx.try_recv() {
            Ok(Some(path)) => {
                self.workspace = path.display().to_string();
                self.history.settings.workspace = Some(path);
                self.auto_edits = false;
                self.folder_picker = None;
                self.mark_dirty();
            }
            Ok(None) | Err(mpsc::TryRecvError::Disconnected) => {
                self.folder_picker = None;
            }
            Err(mpsc::TryRecvError::Empty) => {}
        }
    }
}

#[cfg(windows)]
fn pick_windows_folder(initial: Option<&str>) -> Option<PathBuf> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let init_line = initial
        .filter(|p| Path::new(p).exists())
        .map(|p| format!("$dlg.SelectedPath = '{}'", p.replace('\'', "''")))
        .unwrap_or_default();
    let script = format!(
        "Add-Type -AssemblyName System.Windows.Forms; \
         $dlg = New-Object System.Windows.Forms.FolderBrowserDialog; \
         $dlg.Description = 'Выберите рабочую папку'; \
         $dlg.ShowNewFolderButton = $true; \
         {init_line}; \
         if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Write-Output $dlg.SelectedPath }}"
    );
    let out = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-STA", "-Command", &script])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!path.is_empty()).then(|| PathBuf::from(path))
}

#[cfg(not(windows))]
fn pick_windows_folder(_initial: Option<&str>) -> Option<PathBuf> {
    None
}

impl eframe::App for Desktop {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        self.events();
        self.poll_folder_picker();
        self.sidebar(ctx);
        self.header(ctx);
        self.composer(ctx);
        self.feed(ctx);
        if let Some(dirty) = self.dirty {
            let wait = SAVE_DELAY.saturating_sub(dirty.elapsed());
            if wait.is_zero() {
                self.save();
            } else {
                ctx.request_repaint_after(wait);
            }
        }
    }
}

impl Drop for Desktop {
    fn drop(&mut self) {
        self.stop();
        self.worker.shutdown();
        self.events();
        if self.active.is_some() {
            self.settle_turn(); // The worker ended without a Finished event.
        }
        if self.dirty.is_some() {
            self.save();
        }
    }
}

fn set_theme(ctx: &Context) {
    let mut fonts = egui::FontDefinitions::default();
    let sys_fonts = [
        ("win_segoe_ui", "C:\\Windows\\Fonts\\segoeui.ttf", false),
        ("win_segoe_sym", "C:\\Windows\\Fonts\\seguisym.ttf", false),
        ("win_segoe_emj", "C:\\Windows\\Fonts\\seguiemj.ttf", false),
        ("win_consola", "C:\\Windows\\Fonts\\consola.ttf", true),
    ];
    let mut prop_added = Vec::new();
    let mut mono_added = Vec::new();
    for (name, path, is_mono) in sys_fonts {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert(name.to_owned(), egui::FontData::from_owned(bytes).into());
            if is_mono {
                mono_added.push(name.to_owned());
            } else {
                prop_added.push(name.to_owned());
            }
        }
    }
    if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
        for (idx, name) in prop_added.into_iter().enumerate() {
            family.insert(idx, name);
        }
    }
    if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
        for (idx, name) in mono_added.into_iter().enumerate() {
            family.insert(idx, name);
        }
    }
    ctx.set_fonts(fonts);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.visuals = egui::Visuals::dark();
    style.visuals.panel_fill = PAGE;
    style.visuals.window_fill = CARD;
    style.visuals.extreme_bg_color = PAGE;
    style.visuals.faint_bg_color = CARD;
    style.visuals.override_text_color = Some(INK);
    style.visuals.widgets.inactive.bg_fill = RAISED;
    style.visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    style.visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(6);
    style.visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(6);
    style.visuals.widgets.active.corner_radius = egui::CornerRadius::same(6);
    style.visuals.selection.bg_fill = Color32::from_rgb(35, 60, 86);
    style.visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    ctx.set_style(style);
}

fn model_name(path: &Path) -> &str {
    path.file_name().and_then(|s| s.to_str()).unwrap_or("E8")
}

fn seed(text: &str) -> Result<Option<u64>> {
    let text = text.trim();
    if text.is_empty() {
        Ok(None)
    } else {
        Ok(Some(text.parse().context("Некорректный seed (нужен u64)")?))
    }
}

fn caption(ui: &mut Ui, title: &str) {
    ui.label(RichText::new(title).small().strong().color(MUTED));
}
fn label(ui: &mut Ui, title: &str) {
    ui.label(RichText::new(title).color(MUTED));
}

fn combo<T: Copy + PartialEq>(
    ui: &mut Ui,
    id: &str,
    value: &mut T,
    items: &[T],
    name: impl Fn(T) -> &'static str,
) -> bool {
    let mut changed = false;
    ComboBox::from_id_salt(id)
        .width(ui.available_width())
        .selected_text(name(*value))
        .show_ui(ui, |ui| {
            for &item in items {
                changed |= ui.selectable_value(value, item, name(item)).changed();
            }
        });
    changed
}

fn control(ui: &mut Ui, title: &str, value: DragValue<'_>) -> bool {
    ui.horizontal(|ui| {
        ui.label(RichText::new(title).monospace().small());
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            ui.add(value).changed()
        })
        .inner
    })
    .inner
}

fn notice(ui: &mut Ui, text: &str, color: Color32) {
    if let Some((headline, detail)) = text.split_once('\n') {
        egui::CollapsingHeader::new(RichText::new(headline).color(color)).show(ui, |ui| {
            ui.add(Label::new(detail.trim()).wrap().selectable(true));
            if ui.small_button("Копировать диагностику").clicked() {
                ui.ctx().copy_text(text.to_owned());
            }
        });
    } else {
        ui.add(Label::new(RichText::new(text).color(color)).wrap());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chat::{Outcome, ToolCard},
        encoding::ToolCall,
        worker::tests::worker_with_final_events,
    };

    fn desktop_with_worker(worker: Worker, store: Store) -> Desktop {
        let (approvals, _) = mpsc::channel();
        Desktop {
            history: History::default(),
            store: Some(store),
            store_issue: None,
            dirty: None,
            default_workspace: None,
            assets: Assets::default(),
            worker,
            engine: EngineState::Ready,
            active: Some(Active {
                cancel: Arc::new(AtomicBool::new(false)),
                approvals,
                waiting: None,
                executing: None,
            }),
            focus_card: None,
            follow_after_approval: false,
            live: Step::default(),
            draft: String::new(),
            seed: String::new(),
            workspace: String::new(),
            auto_edits: false,
            stats: Metrics::default(),
            budget: None,
            notice: None,
            folder_picker: None,
        }
    }

    fn pending_card() -> ToolCard {
        ToolCard {
            call: ToolCall {
                name: "write_file".into(),
                arguments: serde_json::json!({"path":"notes.txt", "content":"Привет"})
                    .as_object()
                    .unwrap()
                    .clone(),
            },
            outcome: None,
        }
    }

    #[test]
    fn window_close_persists_completed_tool_events_from_the_worker() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::in_dir(dir.path()).unwrap();
        let id = CallId { step: 0, index: 0 };
        let result = Outcome::Completed("Файл сохранён".into());
        let worker = worker_with_final_events(vec![
            Event::ToolResult(id, result.clone()),
            Event::Finished {
                notice: None,
                error: false,
            },
        ]);
        let mut desktop = desktop_with_worker(worker, store);
        desktop.history.chats[0].turns.push(Turn {
            user: "Сохрани заметку".into(),
            steps: vec![Step {
                tools: vec![pending_card()],
                ..Step::default()
            }],
        });
        desktop.save();
        drop(desktop);
        let loaded = Store::in_dir(dir.path()).unwrap().load().unwrap();
        assert_eq!(
            loaded.chats[0].turns[0].steps[0].tools[0].outcome,
            Some(result)
        );
    }

    #[test]
    fn scrolling_to_approval_makes_its_buttons_visible_with_many_queued_calls() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::in_dir(dir.path()).unwrap();
        let mut desktop = desktop_with_worker(Worker::new(|| {}), store);
        desktop.history.chats[0].turns.push(Turn {
            user: "Сохрани восемь заметок".into(),
            steps: vec![Step {
                tools: vec![pending_card(); 8],
                ..Step::default()
            }],
        });
        let ctx = Context::default();
        let frame = |desktop: &mut Desktop, time| {
            ctx.run(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(900.0, 220.0),
                    )),
                    time: Some(time),
                    ..Default::default()
                },
                |ctx| desktop.feed(ctx),
            )
        };
        let _ = frame(&mut desktop, 0.0);
        let id = CallId { step: 0, index: 0 };
        desktop.active.as_mut().unwrap().waiting = Some(id);
        desktop.focus_card = Some(id);
        let _ = frame(&mut desktop, 0.1);
        let _ = frame(&mut desktop, 1.0);
        let output = frame(&mut desktop, 1.1);
        assert!(output.shapes.iter().any(|shape| matches!(&shape.shape, egui::Shape::Text(text)
            if text.galley.text() == "Разрешить" && shape.clip_rect.contains(text.visual_bounding_rect().center()))));
    }

    #[test]
    fn bundled_proportional_and_code_fonts_cover_cyrillic() {
        let ctx = Context::default();
        set_theme(&ctx);
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            ctx.fonts_mut(|fonts| {
                for font in [
                    egui::FontId::proportional(14.0),
                    egui::FontId::monospace(14.0),
                ] {
                    assert!(fonts.has_glyphs(
                        &font,
                        "Ёж, съешь же ещё этих мягких французских булок, да выпей чаю. ₽ ⚠"
                    ));
                }
            })
        });
    }

    #[test]
    fn seed_field_preserves_all_sixty_four_bits() {
        assert_eq!(seed("18446744073709551615").unwrap(), Some(u64::MAX));
        assert!(seed("18446744073709551616").is_err());
        assert_eq!(seed(" ").unwrap(), None);
    }
}
