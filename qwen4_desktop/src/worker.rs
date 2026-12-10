use crate::{
    chat::{Chat, MAX_TOOL_ROUNDS, Outcome, Settings, Step, plan_prompt},
    encoding::{Qwen4ChatEncoder, Reply},
    engine::{Engine, EngineConfig, Request, TokenRules},
    tools::{self, Decision, PreparedTool, Workspace, check_cancel},
};
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

const POLL: Duration = Duration::from_millis(40);
const GRACE: Duration = Duration::from_secs(3);
const MAX_CALLS: usize = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CallId {
    pub(crate) step: usize,
    pub(crate) index: usize,
}

pub(crate) struct Approval {
    pub(crate) id: CallId,
    pub(crate) decision: Decision,
}

pub(crate) struct Job {
    pub(crate) chat: Chat,
    pub(crate) settings: Settings,
    pub(crate) config: EngineConfig,
    pub(crate) tokenizer: PathBuf,
    pub(crate) workspace: PathBuf,
    pub(crate) auto_edits: bool,
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) approvals: mpsc::Receiver<Approval>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum EngineState {
    #[default]
    Idle,
    Loading,
    Running,
    Ready,
    Unloading,
}

#[derive(Debug, Default)]
pub(crate) struct Metrics {
    pub(crate) tokens: usize,
    pub(crate) speed: Option<f64>,
    pub(crate) prefix_reused: Option<usize>,
}

pub(crate) enum Event {
    Engine(EngineState),
    Plan {
        prompt: usize,
        answer: usize,
        dropped: usize,
    },
    Delta {
        reasoning: String,
        content: String,
        tokens: usize,
        speed: Option<f64>,
    },
    Stats(Metrics),
    Append(Step),
    Await(CallId),
    Executing(CallId),
    ToolResult(CallId, Outcome),
    Finished {
        notice: Option<String>,
        error: bool,
    },
    Issue(String),
}

enum Task {
    Generate(Box<Job>),
    Unload,
    Quit,
}

pub(crate) struct Worker {
    tasks: mpsc::Sender<Task>,
    pub(crate) events: mpsc::Receiver<Event>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Worker {
    pub(crate) fn new(wake: impl Fn() + Send + 'static) -> Self {
        let (tasks, commands) = mpsc::channel();
        let (updates, events) = mpsc::channel();
        let thread = thread::spawn(move || {
            let emit = |event| {
                if updates.send(event).is_ok() {
                    wake();
                }
            };
            let mut runtime = Runtime::default();
            loop {
                match commands.recv_timeout(Duration::from_secs(1)) {
                    Ok(Task::Generate(mut job)) => {
                        let result = drive(&mut job, &emit, |job| runtime.round(job, &emit));
                        let (notice, error) = if job.cancel.load(Ordering::Relaxed) {
                            (Some("Генерация остановлена.".into()), false)
                        } else {
                            match result {
                                Ok(notice) => (notice, false),
                                Err(err) => (Some(format!("{err:#}")), true),
                            }
                        };
                        emit(Event::Finished { notice, error });
                    }
                    Ok(Task::Unload) => {
                        runtime.unload(&emit, GRACE);
                    }
                    Ok(Task::Quit) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if let Some((_, child)) = &mut runtime.engine
                            && !child.is_running()
                        {
                            let log = runtime.unload(&emit, GRACE);
                            emit(Event::Issue(format!(
                                "Движок неожиданно завершился.\n{log}"
                            )));
                        }
                    }
                }
            }
        });
        Self {
            tasks,
            events,
            thread: Some(thread),
        }
    }

    pub(crate) fn submit(&self, job: Job) -> Result<()> {
        self.tasks
            .send(Task::Generate(Box::new(job)))
            .map_err(|_| anyhow!("Фоновый процесс чата остановлен"))
    }

    pub(crate) fn unload(&self) -> Result<()> {
        self.tasks
            .send(Task::Unload)
            .map_err(|_| anyhow!("Фоновый процесс чата остановлен"))
    }

    pub(crate) fn shutdown(&mut self) {
        if let Some(thread) = self.thread.take() {
            let _ = self.tasks.send(Task::Quit);
            let _ = thread.join();
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn wait_for_approval(
    rx: &mpsc::Receiver<Approval>,
    stop: &AtomicBool,
    expected: CallId,
) -> Result<Decision> {
    loop {
        check_cancel(stop)?;
        match rx.recv_timeout(POLL) {
            Ok(approval) if approval.id == expected && approval.decision != Decision::Automatic => {
                return Ok(approval.decision);
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => bail!("Диалог подтверждения закрыт"),
            _ => {}
        }
    }
}

fn drive(
    job: &mut Job,
    emit: &dyn Fn(Event),
    mut generate: impl FnMut(&Job) -> Result<Reply>,
) -> Result<Option<String>> {
    // One verified filesystem capability for the whole turn, including while
    // the model thinks and while the user reviews a call. Web tools don't need it.
    let workspace = if job.settings.tools {
        Workspace::open(&job.workspace).map_err(|err| format!("{err:#}"))
    } else {
        Err("Инструменты отключены".into())
    };
    let round_limit = if job.settings.tools {
        MAX_TOOL_ROUNDS
    } else {
        1
    };
    for _ in 0..round_limit {
        check_cancel(&job.cancel)?;
        let mut reply = generate(job)?;
        check_cancel(&job.cancel)?;
        let ignored = !job.settings.tools && !reply.calls.is_empty();
        if ignored {
            reply.calls.clear();
        }
        ensure!(
            reply.calls.len() <= MAX_CALLS,
            "Модель выдала больше {MAX_CALLS} вызовов за раунд. Ни один не запущен."
        );
        let round = job.chat.turns.last_mut().context("Нет текущего хода")?;
        let step = Step::from(reply);
        let count = step.tools.len();
        emit(Event::Append(step.clone()));
        let step_index = round.steps.len();
        round.steps.push(step);
        if count == 0 {
            return Ok(ignored.then(|| "Инструменты отключены: вызовы модели не запущены.".into()));
        }
        let step = &mut round.steps[step_index];
        for (index, card) in step.tools.iter_mut().enumerate() {
            check_cancel(&job.cancel)?;
            let id = CallId {
                step: step_index,
                index,
            };
            let outcome =
                match PreparedTool::prepare(&card.call, workspace.as_ref().map_err(String::as_str))
                {
                    Err(err) => Outcome::Failed(format!("Error: {err:#}")),
                    Ok(tool) => {
                        let decision = if tool.automatic(job.auto_edits) {
                            Decision::Automatic
                        } else {
                            emit(Event::Await(id));
                            wait_for_approval(&job.approvals, &job.cancel, id)?
                        };
                        if decision == Decision::Reject {
                            Outcome::Rejected
                        } else {
                            emit(Event::Executing(id));
                            match tool.execute(decision, job.auto_edits, &job.cancel) {
                                Ok(text) => Outcome::Completed(text),
                                Err(_) if job.cancel.load(Ordering::Relaxed) => Outcome::Cancelled,
                                Err(err) => Outcome::Failed(format!("Error: {err:#}")),
                            }
                        }
                    }
                };
            card.outcome = Some(outcome.clone());
            emit(Event::ToolResult(id, outcome));
        }
    }
    Ok(Some(format!(
        "Достигнут лимит: {MAX_TOOL_ROUNDS} раундов инструментов."
    )))
}

#[derive(Default)]
struct Runtime {
    encoder: Option<(PathBuf, Qwen4ChatEncoder)>,
    engine: Option<(EngineConfig, Engine)>,
}

impl Runtime {
    fn unload(&mut self, emit: &dyn Fn(Event), grace: Duration) -> String {
        let log = if let Some((_, mut child)) = self.engine.take() {
            emit(Event::Engine(EngineState::Unloading));
            if let Err(err) = child.close(grace) {
                emit(Event::Issue(format!("Выгрузка: {err:#}")));
            }
            child.diagnostics()
        } else {
            String::new()
        };
        emit(Event::Engine(EngineState::Idle));
        log
    }

    fn round(&mut self, job: &Job, emit: &dyn Fn(Event)) -> Result<Reply> {
        if self
            .engine
            .as_ref()
            .is_some_and(|(cfg, _)| cfg != &job.config)
        {
            self.unload(emit, GRACE);
        }
        if self
            .encoder
            .as_ref()
            .is_none_or(|(path, _)| path != &job.tokenizer)
        {
            self.encoder = Some((
                job.tokenizer.clone(),
                Qwen4ChatEncoder::from_file(&job.tokenizer)?,
            ));
        }
        let (_, encoder) = self.encoder.as_mut().expect("loaded tokenizer");
        let schemas = if job.settings.tools {
            tools::schemas()
        } else {
            &[]
        };
        let plan = plan_prompt(encoder, &job.chat, &job.settings, schemas)?;
        emit(Event::Plan {
            prompt: plan.tokens.len(),
            answer: plan.max_new_tokens,
            dropped: plan.dropped_turns,
        });
        check_cancel(&job.cancel)?;

        if !self
            .engine
            .as_mut()
            .is_some_and(|(_, child)| child.is_running())
        {
            emit(Event::Engine(EngineState::Loading));
            match Engine::open(&job.config) {
                Ok(child) => self.engine = Some((job.config.clone(), child)),
                Err(error) => {
                    emit(Event::Engine(EngineState::Idle));
                    return Err(error);
                }
            }
        } else {
            emit(Event::Engine(EngineState::Running));
        }
        let mut preview = StreamPreview::default();
        let request = Request {
            tokens: plan.tokens,
            max_new_tokens: plan.max_new_tokens,
            stream: true,
            sampling: job.settings.sampling,
        };
        let rules = TokenRules {
            vocab: encoder.vocab_size(),
            stop: encoder.stop_ids(),
        };
        let (_, child) = self.engine.as_mut().expect("loaded engine");
        let result = {
            let mut decode = encoder.stream(job.settings.effort);
            child.generate(request, rules, &job.cancel, |ids| {
                if preview.tokens == 0 {
                    emit(Event::Engine(EngineState::Running));
                }
                preview.tokens += ids.len();
                decode(ids, &mut preview.reply)?;
                preview.publish(emit, false);
                Ok(())
            })
        };
        preview.publish(emit, true);
        let answer = match result {
            Ok(result) => result,
            Err(error) => {
                let log = self.unload(emit, Duration::ZERO); // no in-band cancel in V5
                if !log.is_empty() && !job.cancel.load(Ordering::Relaxed) {
                    return Err(anyhow!("{error:#}\n\n{log}"));
                }
                return Err(error);
            }
        };
        emit(Event::Stats(Metrics {
            tokens: answer.generated_tokens.len(),
            speed: answer.tok_per_sec(),
            prefix_reused: Some(answer.prefix_reused),
        }));
        emit(Event::Engine(EngineState::Ready));
        encoder
            .parse_assistant_response_ids(&answer.generated_tokens, job.settings.effort)
            .context("Неполный или некорректный ответ. Вызовы инструментов не запущены.")
    }
}

#[derive(Default)]
struct StreamPreview {
    reply: Reply,
    first: Option<Instant>,
    last: Option<Instant>,
    tokens: usize,
    sent: (usize, usize, usize),
}

impl StreamPreview {
    fn publish(&mut self, emit: &dyn Fn(Event), flush: bool) {
        let now = Instant::now();
        let first = *self.first.get_or_insert(now);
        if self.sent.2 == self.tokens || (!flush && self.last.is_some_and(|last| now - last < POLL))
        {
            return;
        }
        let secs = (now - first).as_secs_f64();
        let speed =
            (self.tokens > 1 && secs > 0.05).then(|| self.tokens.saturating_sub(1) as f64 / secs);
        emit(Event::Delta {
            reasoning: self.reply.reasoning[self.sent.0..].into(),
            content: self.reply.content[self.sent.1..].into(),
            tokens: self.tokens,
            speed,
        });
        self.sent = (
            self.reply.reasoning.len(),
            self.reply.content.len(),
            self.tokens,
        );
        self.last = Some(now);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        chat::{Outcome, Turn},
        encoding::ToolCall,
        engine::Window,
    };

    pub(crate) fn worker_with_final_events(final_events: Vec<Event>) -> Worker {
        let (tasks, commands) = mpsc::channel();
        let (updates, events) = mpsc::channel();
        let thread = thread::spawn(move || {
            assert!(matches!(commands.recv(), Ok(Task::Quit)));
            for event in final_events {
                let _ = updates.send(event);
            }
        });
        Worker {
            tasks,
            events,
            thread: Some(thread),
        }
    }

    #[test]
    fn approval_for_a_different_card_cannot_authorize_this_card() {
        let (tx, rx) = mpsc::channel();
        let id = CallId { step: 4, index: 1 };
        tx.send(Approval {
            id: CallId { step: 3, index: 0 },
            decision: Decision::Allow,
        })
        .unwrap();
        tx.send(Approval {
            id,
            decision: Decision::Reject,
        })
        .unwrap();
        assert_eq!(
            wait_for_approval(&rx, &AtomicBool::new(false), id).unwrap(),
            Decision::Reject
        );
        assert!(wait_for_approval(&rx, &AtomicBool::new(true), id).is_err());
    }

    #[test]
    fn a_repeating_model_executes_at_most_eight_tool_rounds() {
        let dir = tempfile::tempdir().unwrap();
        let (_tx, approvals) = mpsc::channel();
        let mut job = Job {
            chat: Chat {
                turns: vec![Turn {
                    user: "list files".into(),
                    steps: vec![],
                }],
                ..Chat::default()
            },
            settings: Settings {
                tools: true,
                window: Window::C32k,
                ..Settings::default()
            },
            config: EngineConfig {
                executable: "fake".into(),
                model: "fake".into(),
                window: Window::C32k,
            },
            tokenizer: "fake".into(),
            workspace: dir.path().into(),
            auto_edits: false,
            cancel: Arc::new(AtomicBool::new(false)),
            approvals,
        };
        let mut generations = 0;
        let notice = drive(&mut job, &|_| {}, |_| {
            generations += 1;
            Ok(Reply {
                calls: vec![ToolCall {
                    name: "list_dir".into(),
                    arguments: Default::default(),
                }],
                ..Reply::default()
            })
        })
        .unwrap();
        assert!(notice.is_some());
        assert_eq!(generations, 8);
        let steps = &job.chat.turns[0].steps;
        assert_eq!(steps.len(), 8);
        assert!(steps.iter().all(|s| s.tools[0].outcome == Some(Outcome::Completed("(empty directory)".into()))));
    }

    #[test]
    #[ignore = "requires the installed V5 engine, model weights and a compatible GPU"]
    fn real_v5_engine_streams_reuses_prefix_and_unloads() {
        use crate::assets::Assets;
        use std::cell::{Cell, RefCell};

        let assets = Assets::discover();
        let executable = assets.engine.clone().expect("V5 engine must be installed");
        let model = assets
            .models
            .first()
            .expect("E8 model must be installed")
            .clone();
        let tokenizer = assets
            .tokenizer(&model)
            .expect("tokenizer.json must be available");
        let (_tx, approvals) = mpsc::channel();
        let window = if std::env::var_os("QWEN4_DESKTOP_SMOKE_QSA").is_some() {
            Window::C32k
        } else {
            Window::C512
        };
        let job = Job {
            chat: Chat {
                turns: vec![Turn {
                    user: "Ответь одним словом: Привет".into(),
                    steps: vec![],
                }],
                ..Chat::default()
            },
            settings: Settings {
                window,
                max_new_tokens: 12,
                ..Settings::default()
            },
            config: EngineConfig {
                executable,
                model,
                window,
            },
            tokenizer,
            workspace: PathBuf::new(),
            auto_edits: false,
            cancel: Arc::new(AtomicBool::new(false)),
            approvals,
        };
        let stats = RefCell::new(Vec::new());
        let streamed = Cell::new(0);
        let emit = |event| match event {
            Event::Stats(m) => stats.borrow_mut().push(m),
            Event::Delta { .. } => streamed.set(streamed.get() + 1),
            Event::Issue(s) => panic!("{s}"),
            _ => {}
        };
        let mut runtime = Runtime::default();
        let first = runtime.round(&job, &emit).unwrap();
        let second = runtime.round(&job, &emit).unwrap();
        assert!(!first.content.trim().is_empty());
        assert_eq!(first.content, second.content);
        assert!(streamed.get() >= 2);
        let stats = stats.into_inner();
        assert_eq!(stats[0].prefix_reused, Some(0));
        let (_, mut engine) = runtime.engine.take().unwrap();
        engine.close(GRACE).unwrap();
        assert!(!engine.is_running());
        assert!(
            stats[1].prefix_reused.is_some_and(|count| count > 0),
            "{}: V5 did not reuse a prefix. Engine diagnostics:\n{}",
            window.label(),
            engine.diagnostics()
        );
        println!(
            "{}: {:?}; prefix_reused = {:?}; speed = {:?}",
            window.label(),
            second.content.trim(),
            stats[1].prefix_reused,
            stats[1].speed
        );
    }
}
