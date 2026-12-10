use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    io::{BufRead, BufReader, Read, Write},
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

const POLL: Duration = Duration::from_millis(40);
const TOKEN_TIMEOUT: Duration = Duration::from_secs(180);
const STDERR_GRACE: Duration = Duration::from_millis(500);
const LOG_BYTES: usize = 8 * 1024;
const MAX_JSONL_LINE: u64 = 2 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Window {
    #[default]
    C512,
    C32k,
    C64k,
    C128k,
    C256k,
    C512k,
    C1m,
}

impl Window {
    pub(crate) const ALL: [Self; 7] = [
        Self::C512,
        Self::C32k,
        Self::C64k,
        Self::C128k,
        Self::C256k,
        Self::C512k,
        Self::C1m,
    ];

    pub(crate) fn size(self) -> usize {
        match self {
            Self::C512 => 512,
            Self::C32k => 32_768,
            Self::C64k => 65_536,
            Self::C128k => 131_072,
            Self::C256k => 262_144,
            Self::C512k => 524_288,
            Self::C1m => 1_048_576,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::C512 => "512",
            Self::C32k => "32k",
            Self::C64k => "64k",
            Self::C128k => "128k",
            Self::C256k => "256k",
            Self::C512k => "512k",
            Self::C1m => "1M",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EngineConfig {
    pub(crate) executable: PathBuf,
    pub(crate) model: PathBuf,
    pub(crate) window: Window,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Sampling {
    pub(crate) temperature: f64,
    pub(crate) top_p: f64,
    pub(crate) repeat_penalty: f64,
    pub(crate) seed: Option<u64>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            seed: None,
        }
    }
}

#[derive(Serialize)]
pub(crate) struct Request {
    pub(crate) tokens: Vec<u32>,
    pub(crate) max_new_tokens: usize,
    pub(crate) stream: bool,
    #[serde(flatten)]
    pub(crate) sampling: Sampling,
}

#[derive(Debug, Deserialize)]
pub(crate) struct FinalReply {
    pub(crate) generated_tokens: Vec<u32>,
    pub(crate) elapsed_ms: f64,
    pub(crate) prefix_reused: usize,
    max_seq: Option<usize>,
    kv_location: Option<String>,
    qsa: Option<QsaInfo>,
    decode: Option<DecodeInfo>,
}

impl FinalReply {
    pub(crate) fn tok_per_sec(&self) -> Option<f64> {
        let ms = self.decode.as_ref()?.ms;
        (ms > 0.0 && self.generated_tokens.len() > 1)
            .then(|| (self.generated_tokens.len() - 1) as f64 * 1000.0 / ms)
    }
}

#[derive(Debug, Deserialize)]
struct QsaInfo {
    max_seq: usize,
}

#[derive(Debug, Deserialize)]
struct DecodeInfo {
    ms: f64,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WireReply {
    Error {
        error: String,
    },
    Chunk {
        #[serde(rename = "event")]
        _event: TokenEvent,
        tokens: Vec<u32>,
        max_seq: Option<usize>,
    },
    Done(FinalReply),
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum TokenEvent {
    Tokens,
}

pub(crate) struct TokenRules {
    pub(crate) vocab: usize,
    pub(crate) stop: [u32; 2],
}

struct StreamProtocol {
    window: Window,
    rules: TokenRules,
    limit: usize,
    prompt_len: usize,
    streamed: Vec<u32>,
}

impl StreamProtocol {
    fn new(window: Window, vocab: usize, stop: [u32; 2], limit: usize, prompt_len: usize) -> Self {
        Self {
            window,
            rules: TokenRules { vocab, stop },
            limit,
            prompt_len,
            streamed: Vec::new(),
        }
    }

    fn confirm_context(&self, actual: Option<usize>) -> Result<()> {
        ensure!(
            actual.unwrap_or(Window::C512.size()) == self.window.size(),
            "Движок не подтвердил окно {} (max_seq = {actual:?})",
            self.window.label()
        );
        Ok(())
    }

    fn validate(&self, ids: &[u32], limit: usize) -> Result<()> {
        ensure!(
            !ids.is_empty() && ids.len() <= limit,
            "Движок вернул неверное число токенов"
        );
        ensure!(
            ids.iter().all(|&id| (id as usize) < self.rules.vocab)
                && ids[..ids.len() - 1]
                    .iter()
                    .all(|id| !self.rules.stop.contains(id)),
            "Некорректные токены от движка"
        );
        Ok(())
    }

    fn accept(
        &mut self,
        reply: WireReply,
        mut emit: impl FnMut(&[u32]) -> Result<()>,
    ) -> Result<Option<FinalReply>> {
        match reply {
            WireReply::Error { error } => bail!("Движок: {error}"),
            WireReply::Chunk {
                tokens, max_seq, ..
            } => {
                if self.streamed.is_empty() || max_seq.is_some() {
                    self.confirm_context(max_seq)?;
                }
                ensure!(
                    !self
                        .streamed
                        .last()
                        .is_some_and(|id| self.rules.stop.contains(id)),
                    "Токены после конца ответа"
                );
                self.validate(&tokens, self.limit - self.streamed.len())?;
                emit(&tokens)?;
                self.streamed.extend_from_slice(&tokens);
                Ok(None)
            }
            WireReply::Done(reply) => {
                self.confirm_context(reply.max_seq)?;
                if self.window != Window::C512 {
                    ensure!(
                        reply.kv_location.as_deref() == Some("gpu+host")
                            && reply
                                .qsa
                                .as_ref()
                                .is_some_and(|qsa| qsa.max_seq == self.window.size()),
                        "Движок не подтвердил расширенный режим QSA"
                    );
                }
                self.validate(&reply.generated_tokens, self.limit)?;
                ensure!(
                    reply.prefix_reused <= self.prompt_len && reply.elapsed_ms >= 0.0,
                    "Некорректная статистика движка"
                );
                if self.streamed.is_empty() {
                    emit(&reply.generated_tokens)?;
                } else {
                    ensure!(
                        self.streamed == reply.generated_tokens,
                        "Итоговые токены не совпали со стримом"
                    );
                }
                Ok(Some(reply))
            }
        }
    }
}

impl EngineConfig {
    fn command(&self) -> Command {
        let mut cmd = Command::new(&self.executable);
        cmd.arg("--serve").arg("--model-dir").arg(&self.model);
        if let Some(root) = self.model.parent().filter(|p| p.is_absolute()) {
            cmd.current_dir(root);
        }
        if self.window != Window::C512 {
            cmd.arg("--max-seq")
                .arg(self.window.size().to_string())
                .arg("--qsa");
            if self.window == Window::C1m {
                cmd.args(["--ram-budget-mb", "6144"]);
            }
        }
        // Same GPU preset as chat_runner.py; explicit environment overrides win.
        for (key, val) in [
            ("QWEN4_Q8_TILED", "all"),
            ("QWEN4_E8_FAST", "all"),
            ("QWEN4_Q8_DN_PACK", "1"),
            ("QWEN4_E8_DOWN_TILE", "1"),
            ("QWEN4_Q8_PACK", "all"),
            ("QWEN4_E8_GATE_UP_TILE", "1"),
            ("QWEN4_E8_FUSE_DOWN_FWHT", "1"),
        ] {
            if std::env::var_os(key).is_none() {
                cmd.env(key, val);
            }
        }
        cmd
    }
}

enum IoEvent {
    Line(Box<WireReply>),
    Error(anyhow::Error),
    Eof,
}

pub(crate) struct Engine {
    child: Child,
    window: Window,
    input: Option<mpsc::Sender<Request>>,
    output: mpsc::Receiver<IoEvent>,
    stderr: Arc<Mutex<VecDeque<u8>>>,
    stderr_finished: Option<mpsc::Receiver<()>>,
}

impl Engine {
    pub(crate) fn open(config: &EngineConfig) -> Result<Self> {
        Self::spawn(config.command(), config.window)
            .with_context(|| format!("Не удалось запустить {}", config.executable.display()))
    }

    fn spawn(mut command: Command, window: Window) -> Result<Self> {
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let diagnostics = child.stderr.take().expect("piped stderr");
        let (input, requests) = mpsc::channel::<Request>();
        let (io_tx, output) = mpsc::channel();
        let write_errors = io_tx.clone();
        // Writing a 1M-token prompt can block behind GPU startup; the worker
        // must remain able to observe Stop even before the first stdout line.
        thread::spawn(move || {
            for request in requests {
                let sent = (|| -> Result<()> {
                    let mut jsonl = serde_json::to_vec(&request)?;
                    jsonl.push(b'\n');
                    stdin.write_all(&jsonl)?;
                    stdin.flush()?;
                    Ok(())
                })();
                if let Err(error) = sent {
                    let _ = write_errors.send(IoEvent::Error(error.context("Запись в движок")));
                    break;
                }
            }
            // Closing the last sender drops stdin here, delivering EOF.
        });
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = Vec::new();
            loop {
                line.clear();
                let received = reader
                    .by_ref()
                    .take(MAX_JSONL_LINE + 1)
                    .read_until(b'\n', &mut line);
                let (event, last) = match received {
                    Ok(0) => (IoEvent::Eof, true),
                    Ok(n) if n as u64 <= MAX_JSONL_LINE => match serde_json::from_slice(&line) {
                        Ok(reply) => (IoEvent::Line(Box::new(reply)), false),
                        Err(err) => (
                            IoEvent::Error(anyhow!("Некорректная строка JSONL: {err}")),
                            true,
                        ),
                    },
                    Ok(_) => (
                        IoEvent::Error(anyhow!("Слишком длинная строка JSONL от движка")),
                        true,
                    ),
                    Err(err) => (IoEvent::Error(anyhow!("Чтение stdout движка: {err}")), true),
                };
                if io_tx.send(event).is_err() || last {
                    break;
                }
            }
        });
        let stderr = Arc::new(Mutex::new(VecDeque::with_capacity(LOG_BYTES)));
        let buffer = Arc::clone(&stderr);
        let (done, stderr_finished) = mpsc::channel();
        thread::spawn(move || {
            drain_stderr(diagnostics, &buffer);
            let _ = done.send(());
        });
        Ok(Self {
            child,
            window,
            input: Some(input),
            output,
            stderr,
            stderr_finished: Some(stderr_finished),
        })
    }

    pub(crate) fn generate(
        &mut self,
        request: Request,
        rules: TokenRules,
        stop: &AtomicBool,
        mut emit: impl FnMut(&[u32]) -> Result<()>,
    ) -> Result<FinalReply> {
        let prompt_len = request.tokens.len();
        let mut protocol = StreamProtocol::new(
            self.window,
            rules.vocab,
            rules.stop,
            request.max_new_tokens,
            prompt_len,
        );
        let wait = if self.window == Window::C512 {
            TOKEN_TIMEOUT
        } else {
            TOKEN_TIMEOUT.max(Duration::from_secs(60 + prompt_len as u64 / 16))
        };
        self.input
            .as_ref()
            .context("Движок уже выгружен")?
            .send(request)
            .context("stdin движка закрыт")?;
        let mut deadline = Instant::now() + wait;
        loop {
            ensure!(!stop.load(Ordering::Relaxed), "Генерация остановлена");
            match self.output.recv_timeout(POLL) {
                Ok(IoEvent::Line(line)) => {
                    if let Some(reply) = protocol.accept(*line, &mut emit)? {
                        return Ok(reply);
                    }
                    deadline = Instant::now() + TOKEN_TIMEOUT;
                }
                Ok(IoEvent::Error(error)) => return Err(error),
                Ok(IoEvent::Eof) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                    bail!("Движок закрыл stdout до завершения ответа")
                }
                Err(mpsc::RecvTimeoutError::Timeout) if Instant::now() >= deadline => {
                    bail!("Истекло время ожидания ответа движка")
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
    }

    pub(crate) fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub(crate) fn diagnostics(&self) -> String {
        let buf = self.stderr.lock().unwrap_or_else(|err| err.into_inner());
        let text = String::from_utf8_lossy(&buf.iter().copied().collect::<Vec<_>>()).into_owned();
        let lines: Vec<_> = text.lines().collect();
        lines[lines.len().saturating_sub(8)..].join("\n")
    }

    pub(crate) fn close(&mut self, grace: Duration) -> Result<()> {
        self.input.take();
        let deadline = Instant::now() + grace;
        while self.child.try_wait()?.is_none() {
            if Instant::now() >= deadline {
                // It could have exited between try_wait and kill; reap either way.
                if let Err(err) = self.child.kill()
                    && self.child.try_wait()?.is_none()
                {
                    return Err(err.into());
                }
                self.child.wait()?;
                break;
            }
            thread::sleep(POLL);
        }
        if let Some(stderr_finished) = self.stderr_finished.take() {
            // stdout EOF can win the race against the stderr reader. Don't
            // wait indefinitely in case a descendant inherited the pipe.
            let _ = stderr_finished.recv_timeout(STDERR_GRACE);
        }
        Ok(())
    }
}

fn drain_stderr(mut pipe: impl Read, buffer: &Mutex<VecDeque<u8>>) {
    let mut read = [0; 2048];
    while let Ok(n @ 1..) = pipe.read(&mut read) {
        let mut out = buffer.lock().unwrap_or_else(|e| e.into_inner());
        let excess = (out.len() + n).saturating_sub(LOG_BYTES);
        out.drain(..excess);
        out.extend(&read[..n]);
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.close(Duration::from_secs(3));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn wire(line: &str) -> WireReply {
        serde_json::from_str(line).unwrap()
    }

    #[test]
    fn qsa_window_is_confirmed_before_publishing_tokens() {
        let mut p = StreamProtocol::new(Window::C32k, 200, [8, 9], 3, 10);
        let mut emitted = vec![];
        let res = p.accept(wire(r#"{"event":"tokens","tokens":[30]}"#), |ids| {
            emitted.extend_from_slice(ids);
            Ok(())
        });
        assert!(res.is_err());
        assert!(emitted.is_empty());

        let mut p = StreamProtocol::new(Window::C32k, 200, [8, 9], 3, 10);
        p.accept(
            wire(r#"{"event":"tokens","tokens":[30],"max_seq":32768}"#),
            |ids| {
                emitted.extend_from_slice(ids);
                Ok(())
            },
        )
        .unwrap();
        p.accept(wire(r#"{"event":"tokens","tokens":[9]}"#), |ids| {
            emitted.extend_from_slice(ids);
            Ok(())
        })
        .unwrap();
        let done = p.accept(wire(r#"{"generated_tokens":[30,9],"elapsed_ms":150.0,"prefix_reused":4,"max_seq":32768,"kv_location":"gpu+host","qsa":{"max_seq":32768},"decode":{"ms":100.0}}"#), |_| panic!("already streamed")).unwrap().unwrap();
        assert_eq!(emitted, [30, 9]);
        assert_eq!(done.prefix_reused, 4);
    }

    #[test]
    fn mismatched_final_or_early_stop_cannot_be_used() {
        let mut p = StreamProtocol::new(Window::C512, 200, [8, 9], 3, 10);
        p.accept(wire(r#"{"event":"tokens","tokens":[30]}"#), |_| Ok(()))
            .unwrap();
        assert!(
            p.accept(
                wire(r#"{"generated_tokens":[31],"elapsed_ms":150.0,"prefix_reused":0}"#),
                |_| Ok(())
            )
            .is_err()
        );
        let p = &mut StreamProtocol::new(Window::C512, 200, [8, 9], 3, 10);
        assert!(
            p.accept(wire(r#"{"event":"tokens","tokens":[8,30]}"#), |_| Ok(()))
                .is_err()
        );
    }

    #[test]
    fn engine_window_flags_match_the_experimental_engine_contract() {
        let mut config = EngineConfig {
            executable: "engine.exe".into(),
            model: "model with spaces".into(),
            window: Window::C1m,
        };
        let command = config.command();
        assert_eq!(
            command.get_args().collect::<Vec<_>>(),
            [
                "--serve",
                "--model-dir",
                "model with spaces",
                "--max-seq",
                "1048576",
                "--qsa",
                "--ram-budget-mb",
                "6144"
            ]
        );
        config.window = Window::C512;
        assert_eq!(
            config.command().get_args().collect::<Vec<_>>(),
            ["--serve", "--model-dir", "model with spaces"]
        );
    }

    #[test]
    fn sampling_fields_are_on_the_engine_request_not_nested() {
        let request = Request {
            tokens: vec![248045, 20],
            max_new_tokens: 42,
            stream: true,
            sampling: Sampling {
                temperature: 0.7,
                top_p: 0.85,
                repeat_penalty: 1.15,
                seed: Some(123456),
            },
        };
        assert_eq!(
            serde_json::to_value(request).unwrap(),
            json!({"tokens":[248045,20],"max_new_tokens":42,"stream":true,"temperature":0.7,"top_p":0.85,"repeat_penalty":1.15,"seed":123456})
        );
    }

    #[test]
    #[cfg(windows)]
    fn real_child_streams_and_exits_on_stdin_eof() {
        let dir = tempfile::tempdir().unwrap();
        let mut command = crate::tools::powershell(
            r#"$request = [Console]::ReadLine() | ConvertFrom-Json
if ($request.tokens[0] -ne 27 -or $request.max_new_tokens -ne 2 -or -not $request.stream) { exit 2 }
[Console]::WriteLine('{"event":"tokens","tokens":[50]}')
[Console]::WriteLine('{"event":"tokens","tokens":[8]}')
[Console]::WriteLine('{"generated_tokens":[50,8],"elapsed_ms":20.0,"prefix_reused":1,"decode":{"ms":10.0}}')
while ($null -ne [Console]::ReadLine()) { }
Set-Content -LiteralPath 'closed.ok' -Value 'EOF'"#,
        ).unwrap();
        command.current_dir(dir.path());
        let mut engine = Engine::spawn(command, Window::C512).unwrap();
        let mut chunks = Vec::new();
        let result = engine
            .generate(
                Request {
                    tokens: vec![27, 28],
                    max_new_tokens: 2,
                    stream: true,
                    sampling: Sampling::default(),
                },
                TokenRules {
                    vocab: 100,
                    stop: [8, 9],
                },
                &AtomicBool::new(false),
                |ids| {
                    chunks.push(ids.to_vec());
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(chunks, [vec![50], vec![8]]);
        assert_eq!(result.prefix_reused, 1);
        assert_eq!(result.tok_per_sec(), Some(100.0));
        engine.close(Duration::from_secs(3)).unwrap();
        assert!(!engine.is_running());
        assert!(dir.path().join("closed.ok").is_file());
    }

    #[test]
    #[cfg(windows)]
    fn close_collects_the_final_stderr_after_early_stdout_eof() {
        let command = crate::tools::powershell(
            "[void][Console]::ReadLine(); [Console]::Error.WriteLine('final engine diagnostic'); exit 9",
        ).unwrap();
        let mut engine = Engine::spawn(command, Window::C512).unwrap();
        let log = Arc::clone(&engine.stderr);
        let blocked = log.lock().unwrap();
        let result = engine.generate(
            Request {
                tokens: vec![27],
                max_new_tokens: 1,
                stream: true,
                sampling: Sampling::default(),
            },
            TokenRules {
                vocab: 100,
                stop: [8, 9],
            },
            &AtomicBool::new(false),
            |_| panic!("no tokens expected"),
        );
        assert!(result.unwrap_err().to_string().contains("stdout"));
        let deadline = Instant::now() + Duration::from_secs(3);
        while engine.is_running() {
            assert!(Instant::now() < deadline);
            thread::sleep(POLL);
        }
        thread::scope(|scope| {
            let (done, rx) = mpsc::channel();
            let engine = &mut engine;
            let close = scope.spawn(move || {
                engine.close(Duration::ZERO).unwrap();
                done.send(()).unwrap();
            });
            let premature = rx.recv_timeout(Duration::from_millis(100));
            drop(blocked);
            close.join().unwrap();
            assert_eq!(premature, Err(mpsc::RecvTimeoutError::Timeout));
        });
        assert_eq!(engine.diagnostics(), "final engine diagnostic");
    }

    #[test]
    #[cfg(windows)]
    fn stop_is_responsive_when_a_large_request_is_blocked_on_stdin() {
        let command = crate::tools::powershell("Start-Sleep -Seconds 30").unwrap();
        let mut engine = Engine::spawn(command, Window::C1m).unwrap();
        let stop = AtomicBool::new(false);
        let start = Instant::now();
        thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(Duration::from_millis(120));
                stop.store(true, Ordering::Relaxed);
            });
            let request = Request {
                tokens: vec![27; 150_000],
                max_new_tokens: 2,
                stream: true,
                sampling: Sampling::default(),
            };
            assert!(
                engine
                    .generate(
                        request,
                        TokenRules {
                            vocab: 100,
                            stop: [8, 9]
                        },
                        &stop,
                        |_| panic!("no tokens expected")
                    )
                    .is_err()
            );
        });
        engine.close(Duration::ZERO).unwrap();
        assert!(!engine.is_running());
        assert!(start.elapsed() < Duration::from_secs(5));
    }
}
