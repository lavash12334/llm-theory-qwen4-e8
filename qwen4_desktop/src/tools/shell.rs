use anyhow::Result;
use std::{path::Path, sync::atomic::AtomicBool};

#[derive(Debug, Clone, Copy)]
pub(super) enum Shell {
    PowerShell,
    Cmd,
}

#[cfg(windows)]
fn system32() -> Result<std::path::PathBuf> {
    use anyhow::Context as _;
    let root = std::env::var_os("SystemRoot").context("Не задан SystemRoot")?;
    Ok(std::path::PathBuf::from(root).join("System32"))
}

#[cfg(windows)]
pub(crate) fn powershell(script: &str) -> Result<std::process::Command> {
    use base64::Engine as _;
    // Pass exact Unicode source to Windows PowerShell without cmd argument
    // rewriting. No profile, execution-policy override, or downloaded script.
    let bytes: Vec<u8> = script.encode_utf16().flat_map(u16::to_le_bytes).collect();
    let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
    let mut command =
        std::process::Command::new(system32()?.join("WindowsPowerShell/v1.0/powershell.exe"));
    command
        .args([
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-OutputFormat",
            "Text",
            "-EncodedCommand",
        ])
        .arg(encoded);
    Ok(command)
}

impl Shell {
    #[cfg(windows)]
    pub(super) fn run(self, script: &str, cwd: &Path, cancel: &AtomicBool) -> Result<String> {
        use anyhow::{Context as _, bail};
        use command_group::CommandGroup as _;
        use std::{
            io::Read,
            os::windows::process::CommandExt as _,
            process::{Command, Stdio},
            thread,
            time::{Duration, Instant},
        };

        let mut command = match self {
            Self::PowerShell => powershell(&format!(
                "$OutputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)\n{script}"
            ))?,
            Self::Cmd => {
                let mut command = Command::new(system32()?.join("cmd.exe"));
                command
                    .args(["/D", "/U", "/V:OFF", "/S", "/C"])
                    .raw_arg(format!("\"{script}\""));
                command
            }
        };
        command
            .current_dir(cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        super::check_cancel(cancel)?;
        let mut child = command
            .group()
            .creation_flags(0x0800_0000)
            .kill_on_drop(true)
            .spawn()?;
        fn collect(mut pipe: impl Read, cmd: bool) -> String {
            let mut block = [0; 4096];
            let mut bytes = Vec::new();
            while let Ok(n @ 1..) = pipe.read(&mut block) {
                bytes.extend(&block[..n.min(16_384_usize.saturating_sub(bytes.len()))]);
            }
            // cmd /U writes internal command output as UTF-16LE, whereas
            // programs launched from cmd may write UTF-8 themselves.
            let (pairs, _) = bytes.as_chunks::<2>();
            let cyrillic = pairs
                .iter()
                .filter(|pair| (0x0400..=0x052f).contains(&u16::from_le_bytes(**pair)))
                .count();
            if cmd
                && (bytes.starts_with(&[0xff, 0xfe])
                    || pairs.iter().any(|pair| pair[1] == 0)
                    || (cyrillic > 0 && cyrillic >= pairs.len().div_ceil(2)))
            {
                let utf16: Vec<_> = pairs.iter().copied().map(u16::from_le_bytes).collect();
                String::from_utf16_lossy(&utf16)
                    .trim_start_matches('\u{feff}')
                    .to_owned()
            } else {
                String::from_utf8_lossy(&bytes).into_owned()
            }
        }
        let stdout = child.inner().stdout.take().context("stdout не открыт")?;
        let stderr = child.inner().stderr.take().context("stderr не открыт")?;
        let cmd = matches!(self, Self::Cmd);
        let out = thread::spawn(move || collect(stdout, cmd));
        let err = thread::spawn(move || collect(stderr, cmd));
        let deadline = Instant::now() + Duration::from_secs(30);
        let status = loop {
            if super::check_cancel(cancel).is_err() || Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.inner().wait();
                break None;
            }
            if let Some(status) = child.inner().try_wait()? {
                break Some(status);
            }
            thread::sleep(Duration::from_millis(40));
        };
        // Close the Job Object before joining the readers: descendants may
        // still hold a copy of a redirected pipe after the shell has exited.
        drop(child);
        let stdout = out.join().unwrap_or_default();
        let stderr = err.join().unwrap_or_default();
        let Some(status) = status else {
            super::check_cancel(cancel)?;
            bail!("Команда превысила лимит 30 секунд");
        };
        let code = status
            .code()
            .map_or_else(|| status.to_string(), |n| n.to_string());
        Ok(format!(
            "Exit code: {code}\nSTDOUT:\n{}\nSTDERR:\n{}",
            super::shorten(stdout.trim(), 4_000),
            super::shorten(stderr.trim(), 4_000)
        ))
    }

    #[cfg(not(windows))]
    pub(super) fn run(self, _script: &str, _cwd: &Path, _cancel: &AtomicBool) -> Result<String> {
        anyhow::bail!("Инструмент PowerShell / cmd доступен только в Windows")
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn cmd_decodes_cyrillic_without_a_trailing_newline() {
        let dir = tempfile::tempdir().unwrap();
        let text = Shell::Cmd
            .run(
                r#"<nul set /p "=Привет""#,
                dir.path(),
                &AtomicBool::new(false),
            )
            .unwrap();
        assert!(text.contains("STDOUT:\nПривет\n"), "{text:?}");
    }

    #[test]
    fn both_shells_return_utf8_and_exit_status() {
        let dir = tempfile::tempdir().unwrap();
        for (shell, script) in [
            (Shell::PowerShell, "Write-Output 'Привет'; exit 7"),
            (Shell::Cmd, "echo Привет & exit /b 7"),
        ] {
            let text = shell
                .run(script, dir.path(), &AtomicBool::new(false))
                .unwrap();
            assert!(text.contains("Exit code: 7"), "{text}");
            assert!(text.contains("Привет"), "{text}");
        }
    }
}
