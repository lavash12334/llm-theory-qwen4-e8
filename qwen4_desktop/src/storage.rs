use crate::chat::{Chat, Settings};
use anyhow::{Context as _, Result};
use serde::{Deserialize, Serialize};
use std::{
    env, fs, io,
    path::{Path, PathBuf},
};

#[derive(Debug, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct History {
    pub(crate) settings: Settings,
    pub(crate) chats: Vec<Chat>,
    pub(crate) active: usize,
}

impl Default for History {
    fn default() -> Self {
        Self {
            settings: Settings::default(),
            chats: vec![Chat::default()],
            active: 0,
        }
    }
}

pub(crate) struct Store {
    path: PathBuf,
    _lock: fs::File,
}

impl Store {
    pub(crate) fn in_dir(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir).with_context(|| format!("Нет доступа к {}", dir.display()))?;
        // Keep the same lock file across atomic replacements of chats.json.
        let mut options = fs::OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt as _;
            options.share_mode(1 | 2); // FILE_SHARE_READ | FILE_SHARE_WRITE, not DELETE
        }
        let lock = options
            .open(dir.join("chats.lock"))
            .context("Не удалось открыть блокировку истории")?;
        if let Err(err) = fs2::FileExt::try_lock_exclusive(&lock) {
            let reason = if err.raw_os_error() == fs2::lock_contended_error().raw_os_error() {
                "Папка истории уже используется другим экземпляром Qwen4 Desktop"
            } else {
                "Не удалось заблокировать историю"
            };
            return Err(err).with_context(|| format!("{reason}: {}", dir.display()));
        }
        Ok(Self {
            path: dir.join("chats.json"),
            _lock: lock,
        })
    }
    pub(crate) fn load(&self) -> Result<History> {
        let file = match fs::File::open(&self.path) {
            Ok(file) => file,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(History::default()),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("Не удалось открыть {}", self.path.display()));
            }
        };
        let mut history: History =
            serde_json::from_reader(io::BufReader::new(file)).with_context(|| {
                format!(
                    "Не удалось прочитать сохранённые чаты: {}",
                    self.path.display()
                )
            })?;
        if history.chats.is_empty() {
            history.chats.push(Chat::default());
        }
        history.active = history.active.min(history.chats.len() - 1);
        for chat in &mut history.chats {
            chat.cancel_pending_tools();
        }
        Ok(history)
    }

    pub(crate) fn save(&self, history: &History) -> Result<()> {
        let parent = self
            .path
            .parent()
            .context("Нет папки для сохранения чатов")?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
        {
            use std::io::Write as _;
            let mut buf = io::BufWriter::new(tmp.as_file_mut());
            serde_json::to_writer(&mut buf, history)?;
            buf.flush()?;
        }
        tmp.as_file().sync_all()?;
        tmp.persist(&self.path)
            .with_context(|| format!("Не удалось сохранить {}", self.path.display()))?;
        Ok(())
    }
}

pub(crate) fn data_dir() -> Option<PathBuf> {
    if let Some(dir) = env::var_os("QWEN4_DESKTOP_DATA_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        return Some(dir);
    }
    #[cfg(windows)]
    let base = env::var_os("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let base = env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|p| PathBuf::from(p).join(".local/share")));
    base.map(|path| path.join("qwen4_desktop"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chat::{Outcome, Step, ToolCard, Turn},
        encoding::ToolCall,
    };

    #[test]
    fn a_second_instance_cannot_open_the_same_chat_store() {
        let dir = tempfile::tempdir().unwrap();
        let first = Store::in_dir(dir.path()).unwrap();
        let mut history = first.load().unwrap();
        history.chats[0].pinned_facts = "Оригинал".into();
        first.save(&history).unwrap();
        assert!(Store::in_dir(dir.path()).is_err());
        drop(first);
        let second = Store::in_dir(dir.path()).unwrap();
        assert_eq!(second.load().unwrap().chats[0].pinned_facts, "Оригинал");
    }

    #[test]
    fn saved_chats_keep_their_history_and_never_resume_old_pending_calls() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::in_dir(dir.path()).unwrap();
        let mut data = store.load().unwrap();
        data.chats[0].turns.push(Turn {
            user: "Кириллица".into(),
            steps: vec![],
        });
        store.save(&data).unwrap();
        data.chats.push(Chat {
            pinned_facts: "Запомни".into(),
            turns: vec![Turn {
                user: "другой чат".into(),
                steps: vec![Step {
                    tools: vec![ToolCard {
                        call: ToolCall {
                            name: "run_command".into(),
                            arguments: Default::default(),
                        },
                        outcome: None,
                    }],
                    ..Step::default()
                }],
            }],
            ..Chat::default()
        });
        data.active = 1;
        store.save(&data).unwrap();
        let reopened = store.load().unwrap();
        assert_eq!(reopened.active, 1);
        assert_eq!(reopened.chats[0].turns[0].user, "Кириллица");
        assert_eq!(reopened.chats[1].pinned_facts, "Запомни");
        assert_eq!(
            reopened.chats[1].turns[0].steps[0].tools[0].outcome,
            Some(Outcome::Cancelled)
        );
    }

    #[test]
    fn corrupt_chats_are_reported_without_altering_the_previous_file() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::in_dir(dir.path()).unwrap();
        fs::write(&store.path, b"corrupt").unwrap();
        assert!(store.load().is_err());
        assert_eq!(fs::read(&store.path).unwrap(), b"corrupt");
    }
}
