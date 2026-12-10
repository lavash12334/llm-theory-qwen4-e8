use crate::encoding::ToolCall;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::{
        LazyLock,
        atomic::{AtomicBool, Ordering},
    },
};
pub(crate) use workspace::Workspace;

mod shell;
mod web;
mod workspace;

#[cfg(all(test, windows))]
pub(crate) use shell::powershell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    Automatic,
    Allow,
    Reject,
}

#[derive(Debug)]
enum Action {
    Search {
        query: String,
        count: usize,
    },
    Fetch {
        url: url::Url,
        chars: usize,
    },
    List {
        path: PathBuf,
    },
    Read {
        path: PathBuf,
        start: usize,
        end: usize,
    },
    Write {
        path: PathBuf,
        content: String,
    },
    Edit {
        path: PathBuf,
        target: String,
        replacement: String,
    },
    Shell {
        cwd: PathBuf,
        shell: shell::Shell,
        command: String,
    },
}

#[derive(Debug)]
pub(crate) struct PreparedTool<'a> {
    action: Action,
    workspace: Option<&'a Workspace>,
}

impl<'a> PreparedTool<'a> {
    pub(crate) fn prepare(
        call: &ToolCall,
        workspace: std::result::Result<&'a Workspace, &str>,
    ) -> Result<Self> {
        let text = |name, default: Option<&str>| -> Result<String> {
            match call.arguments.get(name) {
                Some(Value::String(s)) => Ok(s.clone()),
                Some(_) => bail!("Параметр «{name}» должен быть строкой"),
                None => default
                    .map(str::to_owned)
                    .with_context(|| format!("Отсутствует параметр «{name}»")),
            }
        };
        let number =
            |name, default: usize, range: std::ops::RangeInclusive<usize>| -> Result<usize> {
                let n = match call.arguments.get(name) {
                    Some(v) => v
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .with_context(|| format!("Параметр «{name}» должен быть целым числом"))?,
                    None => default,
                };
                ensure!(
                    range.contains(&n),
                    "Параметр «{name}» вне диапазона {range:?}"
                );
                Ok(n)
            };
        let path = |key, default, directory| {
            let p = workspace::relative(&text(key, default)?)?;
            ensure!(directory || p != Path::new("."), "Нужен путь к файлу");
            Ok(p)
        };
        let (action, accepted): (Action, &[&str]) = match call.name.as_str() {
            "web_search" => {
                let query = text("query", None)?;
                ensure!(
                    !query.trim().is_empty() && query.len() <= 2048,
                    "Нужен непустой поисковый запрос до 2048 байт"
                );
                (
                    Action::Search {
                        query,
                        count: number("max_results", 5, 1..=8)?,
                    },
                    &["query", "max_results"],
                )
            }
            "fetch_url" => (
                Action::Fetch {
                    url: web::validated_url(&text("url", None)?)?,
                    chars: number("max_chars", 8_000, 1..=24_000)?,
                },
                &["url", "max_chars"],
            ),
            "list_dir" => (
                Action::List {
                    path: path("path", Some("."), true)?,
                },
                &["path"],
            ),
            "read_file" => {
                let start = number("start_line", 1, 1..=2_000_000)?;
                let end = number("end_line", start + 199, start..=2_000_300)?.min(start + 299);
                (
                    Action::Read {
                        path: path("path", None, false)?,
                        start,
                        end,
                    },
                    &["path", "start_line", "end_line"],
                )
            }
            "write_file" => (
                Action::Write {
                    path: path("path", None, false)?,
                    content: text("content", None)?,
                },
                &["path", "content"],
            ),
            "edit_file" => {
                let target = text("target", None)?;
                ensure!(!target.is_empty(), "Блок для замены не может быть пустым");
                (
                    Action::Edit {
                        path: path("path", None, false)?,
                        target,
                        replacement: text("replacement", None)?,
                    },
                    &["path", "target", "replacement"],
                )
            }
            "run_command" => {
                let command = text("command", None)?;
                ensure!(
                    !command.trim().is_empty() && !command.contains('\0') && command.len() <= 4_000,
                    "Нужна команда без NUL, до 4000 байт"
                );
                let shell = match text("shell", Some("powershell"))?.as_str() {
                    "powershell" => shell::Shell::PowerShell,
                    "cmd" => shell::Shell::Cmd,
                    _ => bail!("Выбери powershell или cmd"),
                };
                (
                    Action::Shell {
                        cwd: path("cwd", Some("."), true)?,
                        shell,
                        command,
                    },
                    &["command", "cwd", "shell"],
                )
            }
            name => bail!("Неизвестный инструмент: {name}"),
        };
        if let Some(key) = call
            .arguments
            .keys()
            .find(|key| !accepted.contains(&key.as_str()))
        {
            bail!("Неизвестный параметр «{key}»");
        }
        let workspace = match action {
            Action::Search { .. } | Action::Fetch { .. } => None,
            _ => Some(workspace.map_err(|err| anyhow::anyhow!("{err}"))?),
        };
        Ok(Self { action, workspace })
    }

    pub(crate) fn automatic(&self, auto_edits: bool) -> bool {
        match self.action {
            Action::Write { .. } | Action::Edit { .. } => auto_edits,
            Action::Shell { .. } => false,
            _ => true,
        }
    }

    pub(crate) fn execute(
        self,
        decision: Decision,
        auto_edits: bool,
        cancel: &AtomicBool,
    ) -> Result<String> {
        ensure!(
            decision == Decision::Allow
                || (decision == Decision::Automatic && self.automatic(auto_edits)),
            "Требуется явное подтверждение запуска инструмента"
        );
        check_cancel(cancel)?;
        let workspace = || self.workspace.expect("local tool has a bound workspace");
        match self.action {
            Action::Search { query, count } => web::search(&query, count, cancel),
            Action::Fetch { url, chars } => web::fetch(url, chars, cancel),
            Action::List { path } => workspace().list(&path),
            Action::Read { path, start, end } => workspace().read(&path, start, end),
            Action::Write { path, content } => workspace().write(&path, &content, cancel),
            Action::Edit {
                path,
                target,
                replacement,
            } => workspace().edit(&path, &target, &replacement, cancel),
            Action::Shell {
                cwd,
                shell,
                command,
            } => workspace().with_directory(&cwd, |path| shell.run(&command, path, cancel)),
        }
    }
}

pub(crate) fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "Остановлено");
    Ok(())
}

pub(crate) fn shorten(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((offset, _)) => format!("{}\n...[truncated]", &text[..offset]),
        None => text.to_owned(),
    }
}

pub(crate) fn schemas() -> &'static [Value] {
    static SCHEMAS: LazyLock<Vec<Value>> = LazyLock::new(|| {
        let signature = |name, description, properties, required: &[&str]| {
            json!({
                "type": "function", "function": { "name": name, "description": description, "parameters": {
                    "type":"object", "properties":properties, "required":required, "additionalProperties":false
                } }
            })
        };
        let path = || json!({"type":"string","description":"Relative path under the configured workspace."});
        let string = || json!({"type":"string"});
        vec![
            signature(
                "web_search",
                "Search DuckDuckGo for titles, URLs, and snippets.",
                json!({"query":string(),"max_results":{"type":"integer","minimum":1,"maximum":8,"default":5}}),
                &["query"],
            ),
            signature(
                "fetch_url",
                "Get text from a public HTTP or HTTPS URL.",
                json!({"url":string(),"max_chars":{"type":"integer","maximum":24000,"default":8000}}),
                &["url"],
            ),
            signature(
                "list_dir",
                "List files and directories in the local workspace.",
                json!({"path":path()}),
                &[],
            ),
            signature(
                "read_file",
                "Read a range of lines from a UTF-8 text file.",
                json!({"path":path(),"start_line":{"type":"integer","minimum":1,"default":1},"end_line":{"type":"integer","minimum":1}}),
                &["path"],
            ),
            signature(
                "write_file",
                "Create or replace a workspace file with UTF-8 content.",
                json!({"path":path(),"content":string()}),
                &["path", "content"],
            ),
            signature(
                "edit_file",
                "Replace a unique exact text block in a workspace file.",
                json!({"path":path(),"target":string(),"replacement":string()}),
                &["path", "target", "replacement"],
            ),
            signature(
                "run_command",
                "Run an explicitly user-approved Windows shell command. Returns its exit code, stdout and stderr.",
                json!({"command":string(),"cwd":path(),"shell":{"type":"string","enum":["powershell","cmd"],"default":"powershell"}}),
                &["command"],
            ),
        ]
    });
    &SCHEMAS
}

pub(crate) fn integer_parameter(tool: &str, parameter: &str) -> bool {
    schemas().iter().any(|schema| {
        let function = &schema["function"];
        function["name"] == tool
            && function["parameters"]["properties"][parameter]["type"] == "integer"
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::fs;

    fn call(name: &str, args: Value) -> ToolCall {
        ToolCall {
            name: name.into(),
            arguments: args.as_object().unwrap().clone(),
        }
    }

    #[test]
    fn command_can_never_use_automatic_approval() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = Workspace::open(dir.path()).unwrap();
        let command = PreparedTool::prepare(
            &call("run_command", json!({"command":"Write-Output hello"})),
            Ok(&workspace),
        )
        .unwrap();
        assert!(!command.automatic(true));
        let error = command
            .execute(Decision::Automatic, true, &AtomicBool::new(false))
            .unwrap_err();
        assert!(error.to_string().contains("подтверждение"));
    }

    #[test]
    fn denied_file_write_has_no_side_effect() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = Workspace::open(dir.path()).unwrap();
        let write = PreparedTool::prepare(
            &call(
                "write_file",
                json!({"path":"notes.txt", "content":"Привет"}),
            ),
            Ok(&workspace),
        )
        .unwrap();
        assert!(!write.automatic(false));
        assert!(write.automatic(true));
        assert!(
            write
                .execute(Decision::Reject, true, &AtomicBool::new(false))
                .is_err()
        );
        assert!(!dir.path().join("notes.txt").exists());
    }

    #[test]
    fn approving_a_write_never_grants_access_to_a_replacement_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("workspace");
        fs::create_dir(&root).unwrap();
        let workspace = Workspace::open(&root).unwrap();
        let action = PreparedTool::prepare(
            &call(
                "write_file",
                json!({"path":"notes.txt", "content":"approved"}),
            ),
            Ok(&workspace),
        )
        .unwrap();
        let moved = fs::rename(&root, dir.path().join("original")).is_ok();
        if moved {
            fs::create_dir(&root).unwrap();
            fs::write(root.join("notes.txt"), "keep").unwrap();
        }
        let result = action.execute(Decision::Allow, false, &AtomicBool::new(false));
        if moved {
            assert_eq!(fs::read_to_string(root.join("notes.txt")).unwrap(), "keep");
        } else {
            result.unwrap();
            assert_eq!(
                fs::read_to_string(root.join("notes.txt")).unwrap(),
                "approved"
            );
        }
    }

    #[test]
    fn edit_matches_lf_against_crlf_and_keeps_the_files_line_endings() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = Workspace::open(dir.path()).unwrap();
        let path = dir.path().join("notes.txt");
        fs::write(&path, "\u{feff}Начало\r\nстарый\r\nзаметка\r\nконец\n").unwrap();
        PreparedTool::prepare(
            &call("edit_file", json!({"path":"notes.txt", "target":"старый\nзаметка", "replacement":"новый\nтекст\nещё"})),
            Ok(&workspace),
        )
        .unwrap()
        .execute(Decision::Allow, false, &AtomicBool::new(false))
        .unwrap();
        assert_eq!(
            fs::read_to_string(path).unwrap(),
            "\u{feff}Начало\r\nновый\r\nтекст\r\nещё\r\nконец\n"
        );
    }

    #[test]
    fn edit_rejects_ambiguous_matches_even_with_mixed_line_endings() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = Workspace::open(dir.path()).unwrap();
        let path = dir.path().join("notes.txt");
        let original = "слово\r\nслово\nслово\n";
        fs::write(&path, original).unwrap();
        let result = PreparedTool::prepare(
            &call(
                "edit_file",
                json!({"path":"notes.txt", "target":"слово\nслово", "replacement":"нет"}),
            ),
            Ok(&workspace),
        )
        .unwrap()
        .execute(Decision::Allow, false, &AtomicBool::new(false));
        assert!(result.is_err());
        assert_eq!(fs::read_to_string(path).unwrap(), original);
    }

    #[test]
    fn approved_writes_and_exact_edits_use_utf8() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = Workspace::open(dir.path()).unwrap();
        let run = |name, args| {
            PreparedTool::prepare(&call(name, args), Ok(&workspace))?.execute(
                Decision::Allow,
                false,
                &AtomicBool::new(false),
            )
        };
        run(
            "write_file",
            json!({"path":"подпапка/notes.txt", "content":"Привет\r\nповтор повтор\r\n"}),
        )
        .unwrap();
        let path = dir.path().join("подпапка/notes.txt");
        assert!(
            run(
                "edit_file",
                json!({"path":"подпапка/notes.txt", "target":"повтор", "replacement":"нет"})
            )
            .is_err()
        );
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "Привет\r\nповтор повтор\r\n"
        );
        run(
            "edit_file",
            json!({"path":"подпапка/notes.txt", "target":"Привет", "replacement":"Здравствуй"}),
        )
        .unwrap();
        let out = run(
            "read_file",
            json!({"path":"подпапка/notes.txt", "start_line":1, "end_line":1}),
        )
        .unwrap();
        assert!(out.contains("1: Здравствуй"));
        assert!(!out.contains("повтор"));
    }

    #[test]
    fn malformed_arguments_cannot_default_to_a_destructive_write() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = Workspace::open(dir.path()).unwrap();
        let notes = dir.path().join("notes.txt");
        fs::write(&notes, "keep").unwrap();
        for args in [
            json!({"path":"notes.txt"}),
            json!({"path":"notes.txt", "content":false}),
        ] {
            assert!(PreparedTool::prepare(&call("write_file", args), Ok(&workspace)).is_err());
        }
        assert_eq!(fs::read_to_string(notes).unwrap(), "keep");
    }
}
