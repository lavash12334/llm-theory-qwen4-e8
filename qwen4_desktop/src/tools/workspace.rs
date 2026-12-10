use anyhow::{Context, Result, bail, ensure};
use cap_fs_ext::{DirExt as _, FollowSymlinks, MetadataExt as _, OpenOptionsFollowExt as _};
use cap_std::{
    ambient_authority,
    fs::{Dir, File, Metadata, OpenOptions},
};
use std::{
    borrow::Cow,
    ffi::OsStr,
    io::{self, Read, Write},
    path::{Component, Path, PathBuf},
    sync::atomic::AtomicBool,
};

const MAX_FILE: usize = 2 * 1024 * 1024;

pub(super) fn relative(raw: &str) -> Result<PathBuf> {
    ensure!(
        !raw.is_empty() && raw.len() <= 4096 && !raw.starts_with(['/', '\\']),
        "Нужен относительный путь в рабочей папке"
    );
    let mut path = PathBuf::new();
    for component in raw.split(['/', '\\']) {
        if matches!(component, "" | ".") {
            continue;
        }
        ensure!(
            component != ".."
                && !component.ends_with(['.', ' '])
                && !component
                    .chars()
                    .any(|c| c.is_control() || "<>:\"|?*~".contains(c)),
            "Небезопасный компонент пути: {component:?}"
        );
        let base = component
            .split('.')
            .next()
            .unwrap_or("")
            .trim_end()
            .to_ascii_uppercase();
        let numbered_device = ["COM", "LPT"].iter().any(|prefix| {
            base.strip_prefix(prefix).is_some_and(|n| {
                (n.len() == 1 && n.as_bytes()[0].is_ascii_digit()) || matches!(n, "¹" | "²" | "³")
            })
        });
        let lower = component.to_ascii_lowercase();
        ensure!(
            !matches!(
                base.as_str(),
                "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$" | "CLOCK$"
            ) && !numbered_device,
            "Зарезервированное имя устройства: {component}"
        );
        ensure!(
            !matches!(lower.as_str(), ".git" | ".ssh" | ".env") && !lower.starts_with(".env."),
            "Служебный путь недоступен: {component}"
        );
        path.push(component);
    }
    if path.as_os_str().is_empty() {
        path.push(".");
    }
    Ok(path)
}

#[derive(Debug)]
pub(crate) struct Workspace {
    path: PathBuf,
    dirs: Vec<Dir>,
}

impl Workspace {
    pub(crate) fn open(root: &Path) -> Result<Self> {
        let anchor = root
            .ancestors()
            .last()
            .filter(|p| p.is_absolute())
            .context("Укажи абсолютный путь к рабочей папке")?;
        #[cfg(windows)]
        {
            use std::path::Prefix;
            ensure!(
                matches!(anchor.components().next(), Some(Component::Prefix(p)) if matches!(p.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_))),
                "Рабочая папка должна находиться на диске Windows (например, C:\\workspace)"
            );
        }
        let mut dirs = vec![Dir::open_ambient_dir(anchor, ambient_authority())?];
        walk_dirs(&mut dirs, root.strip_prefix(anchor)?, false)
            .with_context(|| format!("Не удалось открыть рабочую папку {}", root.display()))?;
        Ok(Self {
            path: root.to_owned(),
            dirs,
        })
    }

    fn open_dirs(&self, path: &Path, create: bool) -> Result<Vec<Dir>> {
        let mut dirs = vec![self.dirs.last().expect("workspace root").try_clone()?];
        walk_dirs(&mut dirs, path, create)?;
        Ok(dirs)
    }

    pub(super) fn with_directory<T>(
        &self,
        path: &Path,
        run: impl FnOnce(&Path) -> Result<T>,
    ) -> Result<T> {
        // Command::current_dir takes a path. Keep the whole verified ancestry
        // open across launch: cap-std's directory handles deny deletion/rename on Windows.
        let _guards = self.open_dirs(path, false)?;
        run(&self.path.join(path))
    }

    pub(super) fn list(&self, path: &Path) -> Result<String> {
        let dirs = self.open_dirs(path, false)?;
        let mut entries = dirs
            .last()
            .expect("workspace root")
            .entries()?
            .take(151)
            .collect::<io::Result<Vec<_>>>()?;
        let truncated = entries.len() > 150;
        entries.truncate(150);
        entries.sort_by_key(|e| e.file_name().to_string_lossy().to_lowercase());
        let mut lines = Vec::new();
        for entry in entries {
            let meta = entry.metadata()?;
            let marker = if is_link(&meta) {
                "LINK"
            } else if meta.is_dir() {
                "DIR"
            } else {
                "FILE"
            };
            lines.push(format!(
                "[{marker}] {}",
                entry.file_name().to_string_lossy()
            ));
        }
        if truncated {
            lines.push("...[truncated]".to_owned());
        }
        Ok(if lines.is_empty() {
            "(empty directory)".to_owned()
        } else {
            super::shorten(&lines.join("\n"), 16_000)
        })
    }

    pub(super) fn read(&self, path: &Path, start: usize, end: usize) -> Result<String> {
        let dirs = self.open_dirs(path.parent().context("Нет родительского каталога")?, false)?;
        let parent = dirs.last().expect("workspace root");
        let name = path.file_name().context("Нет имени файла")?;
        let text = read_text(parent, name)?;
        let lines = text
            .trim_start_matches('\u{feff}')
            .lines()
            .enumerate()
            .skip(start - 1)
            .take(end - start + 1)
            .map(|(i, line)| format!("{}: {line}", i + 1))
            .collect::<Vec<_>>();
        Ok(format!(
            "File: {}\n{}",
            path.display(),
            super::shorten(&lines.join("\n"), 16_000)
        ))
    }

    pub(super) fn write(&self, path: &Path, content: &str, cancel: &AtomicBool) -> Result<String> {
        ensure!(
            content.len() <= MAX_FILE,
            "Файл слишком большой (лимит 2 МиБ)"
        );
        super::check_cancel(cancel)?;
        let dirs = self.open_dirs(path.parent().context("Нет родительского каталога")?, true)?;
        let parent = dirs.last().expect("workspace root");
        let name = path.file_name().context("Нет имени файла")?;
        replace(parent, name, content, cancel)?;
        Ok(format!(
            "Wrote {} UTF-8 bytes to {}",
            content.len(),
            path.display()
        ))
    }

    pub(super) fn edit(
        &self,
        path: &Path,
        target: &str,
        replacement: &str,
        cancel: &AtomicBool,
    ) -> Result<String> {
        let dirs = self.open_dirs(path.parent().context("Нет родительского каталога")?, false)?;
        let parent = dirs.last().expect("workspace root");
        let name = path.file_name().context("Нет имени файла")?;
        let mut original = read_text(parent, name)?;
        let normalized = normalized_lines(&original);
        let target = normalized_lines(target);
        let first = normalized
            .find(target.as_ref())
            .context("Блок для замены не найден")?;
        let next = first + normalized[first..].chars().next().map_or(0, char::len_utf8);
        ensure!(
            !normalized[next..].contains(target.as_ref()),
            "Блок для замены найден более одного раза"
        );
        let first_raw = original_offset(&original, first);
        let end_raw = original_offset(&original, first + target.len());
        let replacement = {
            let endings = line_endings(&original[first_raw..end_raw]);
            let fallback = endings
                .clone()
                .next()
                .or_else(|| line_endings(&original[end_raw..]).next())
                .or_else(|| line_endings(&original[..first_raw]).next_back());
            match fallback {
                Some(fallback) => normalize_replacement(replacement, endings, fallback),
                None => replacement.to_owned(),
            }
        };
        ensure!(
            original.len() - (end_raw - first_raw) + replacement.len() <= MAX_FILE,
            "Файл слишком большой (лимит 2 МиБ)"
        );
        original.replace_range(first_raw..end_raw, &replacement);
        replace(parent, name, &original, cancel)?;
        Ok(format!("Updated {}", path.display()))
    }
}

fn walk_dirs(dirs: &mut Vec<Dir>, path: &Path, create: bool) -> Result<()> {
    for component in path.components() {
        let name = match component {
            Component::Normal(name) => name,
            Component::CurDir => continue,
            _ => bail!("Небезопасный путь к каталогу: {}", path.display()),
        };
        let parent = dirs.last().expect("workspace root");
        let child = match parent.open_dir_nofollow(name) {
            Err(err) if create && err.kind() == io::ErrorKind::NotFound => {
                match parent.create_dir(name) {
                    Err(err) if err.kind() != io::ErrorKind::AlreadyExists => {
                        return Err(err.into());
                    }
                    _ => {}
                }
                parent.open_dir_nofollow(name)
            }
            result => result,
        }
        .with_context(|| {
            format!(
                "Не удалось открыть каталог {} без перехода по ссылкам",
                name.to_string_lossy()
            )
        })?;
        ensure!(
            !is_link(&child.dir_metadata()?),
            "Точки повторной обработки запрещены"
        );
        dirs.push(child);
    }
    Ok(())
}

fn checked_target(parent: &Dir, name: &OsStr, allow_missing: bool) -> Result<()> {
    match parent.symlink_metadata(name) {
        Ok(meta) => ensure!(
            !is_link(&meta) && meta.is_file(),
            "Цель не является обычным файлом"
        ),
        Err(err) if allow_missing && err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    Ok(())
}

fn replace(parent: &Dir, name: &OsStr, text: &str, cancel: &AtomicBool) -> Result<()> {
    super::check_cancel(cancel)?;
    checked_target(parent, name, true)?;
    let mut tmp = cap_tempfile::TempFile::new(parent)?;
    tmp.write_all(text.as_bytes())?;
    tmp.as_file().sync_all()?;
    checked_target(parent, name, true)?;
    super::check_cancel(cancel)?;
    // The rename replaces a directory entry; it does not open the target for writing.
    tmp.replace(name)?;
    Ok(())
}

fn read_text(parent: &Dir, name: &OsStr) -> Result<String> {
    checked_target(parent, name, false)?;
    let file: File = parent.open_with(
        name,
        OpenOptions::new().read(true).follow(FollowSymlinks::No),
    )?;
    let meta = file.metadata()?;
    ensure!(
        !is_link(&meta) && meta.is_file() && meta.nlink() == 1,
        "Для чтения нужен обычный файл без жёстких ссылок"
    );
    let mut bytes = Vec::new();
    file.take(MAX_FILE as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_FILE {
        bail!("Файл слишком большой (лимит 2 МиБ)");
    }
    String::from_utf8(bytes).context("Файл не является текстом в UTF-8")
}

fn normalized_lines(text: &str) -> Cow<'_, str> {
    if text.contains("\r\n") {
        text.replace("\r\n", "\n").into()
    } else {
        text.into()
    }
}

fn original_offset(original: &str, mut offset: usize) -> usize {
    for (cr, _) in original.match_indices("\r\n") {
        if cr >= offset {
            break;
        }
        offset += 1;
    }
    offset
}

fn line_endings(text: &str) -> impl DoubleEndedIterator<Item = &'static str> + Clone + '_ {
    text.match_indices('\n').map(|(lf, _)| {
        if lf > 0 && text.as_bytes()[lf - 1] == b'\r' {
            "\r\n"
        } else {
            "\n"
        }
    })
}

fn normalize_replacement(
    text: &str,
    mut endings: impl Iterator<Item = &'static str>,
    fallback: &'static str,
) -> String {
    let mut result = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        if let Some(line) = line.strip_suffix('\n') {
            result.push_str(line.strip_suffix('\r').unwrap_or(line));
            result.push_str(endings.next().unwrap_or(fallback));
        } else {
            result.push_str(line);
        }
    }
    result
}

fn is_link(meta: &Metadata) -> bool {
    #[cfg(windows)]
    {
        use cap_fs_ext::OsMetadataExt as _;
        meta.file_attributes() & 0x400 != 0 // FILE_ATTRIBUTE_REPARSE_POINT
    }
    #[cfg(not(windows))]
    meta.file_type().is_symlink()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn rejects_traversal_absolute_paths_devices_and_ntfs_streams() {
        for raw in [
            "../note.txt",
            r"x\..\note.txt",
            r"C:\note.txt",
            r"\\server\folder\note.txt",
            "/note.txt",
            "note.txt:stream",
            "foo/COM1.txt",
            "LPT²",
            "foo/NUL .txt",
            "notes. ",
            ".git/config",
        ] {
            assert!(relative(raw).is_err(), "accepted {raw}");
        }
        assert_eq!(
            relative("./тест/заметка.txt").unwrap(),
            PathBuf::from("тест/заметка.txt")
        );
    }

    #[test]
    fn a_directory_link_cannot_redirect_a_write_out_of_the_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("root");
        let other = dir.path().join("other");
        fs::create_dir(&root).unwrap();
        fs::create_dir(&other).unwrap();
        make_directory_link(&root, &other);
        let ws = Workspace::open(&root).unwrap();
        assert!(
            ws.write(
                &relative("link/test.txt").unwrap(),
                "a",
                &AtomicBool::new(false)
            )
            .is_err()
        );
        assert!(!other.join("test.txt").exists());
    }

    #[test]
    fn the_selected_root_cannot_be_reparsed_into_another_directory() {
        let dir = tempfile::tempdir().unwrap();
        let other = dir.path().join("target");
        fs::create_dir(&other).unwrap();
        make_directory_link(dir.path(), &other);
        assert!(Workspace::open(&dir.path().join("link")).is_err());
    }

    #[test]
    fn a_hard_link_does_not_expose_data_outside_the_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("workspace");
        fs::create_dir(&root).unwrap();
        fs::write(dir.path().join("outside.txt"), "outside").unwrap();
        fs::hard_link(dir.path().join("outside.txt"), root.join("linked.txt")).unwrap();
        let workspace = Workspace::open(&root).unwrap();
        assert!(workspace.read(Path::new("linked.txt"), 1, 1).is_err());
    }

    fn make_directory_link(parent: &Path, target: &Path) {
        #[cfg(windows)]
        {
            let status = std::process::Command::new("cmd.exe")
                .args(["/D", "/C", "mklink", "/J", "link"])
                .arg(target)
                .current_dir(parent)
                .output()
                .unwrap();
            assert!(
                status.status.success(),
                "{}",
                String::from_utf8_lossy(&status.stderr)
            );
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink(target, parent.join("link")).unwrap();
    }
}
