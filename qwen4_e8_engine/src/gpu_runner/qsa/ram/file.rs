use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::{ffi::OsStrExt, fs::OpenOptionsExt, io::AsRawHandle};
use std::path::Path;
use std::sync::{atomic::{AtomicU64, Ordering}, Arc};

use memmap2::{MmapMut, MmapOptions};

pub(super) const PAGES_PER_EXTENT: usize = 256;
const DISK_HEADROOM: u64 = 3 * 1024 * 1024 * 1024;
const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
const FILE_ALLOCATION_INFO: i32 = 5;
static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

#[link(name = "kernel32")]
extern "system" {
    fn GetDiskFreeSpaceExW(dir: *const u16, available: *mut u64, total: *mut u64, free: *mut u64) -> i32;
    fn SetFileInformationByHandle(file: *mut c_void, class: i32, data: *const c_void, len: u32) -> i32;
}

pub(super) fn capacity(dir: &Path) -> Result<usize, String> {
    let name: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut available = 0u64;
    // SAFETY: a nul-terminated Win32 directory name and one writable u64.
    if unsafe { GetDiskFreeSpaceExW(name.as_ptr(), &mut available, std::ptr::null_mut(), std::ptr::null_mut()) } == 0 {
        return Err(format!("Cannot query QSA temporary disk at {}: {}", dir.display(), io::Error::last_os_error()));
    }
    Ok(available.saturating_sub(DISK_HEADROOM).min(usize::MAX as u64) as usize)
}

// The view must unmap before the private, delete-on-close file is closed.
struct Extent {
    view: MmapMut,
    _file: File,
}

impl Extent {
    fn new(dir: &Path, bytes: usize) -> Result<Self, String> {
        let usable = capacity(dir)?;
        if bytes > usable {
            return Err(format!("QSA temporary disk space fell below its reserve at {}: need {bytes} bytes for the next extent, {usable} usable (3 GiB reserved)", dir.display()));
        }
        Self::open(dir, bytes).map_err(|e| format!("Cannot allocate QSA temporary KV extent ({bytes} bytes) at {}: {e}", dir.display()))
    }

    fn open(dir: &Path, bytes: usize) -> io::Result<Self> {
        let file = loop {
            let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("qwen4-qsa-{}-{id}.kv", std::process::id()));
            match OpenOptions::new().read(true).write(true).create_new(true)
                .share_mode(0).custom_flags(FILE_FLAG_DELETE_ON_CLOSE).open(path)
            {
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                other => break other?,
            }
        };
        // Reserve actual disk blocks before mapping, so out-of-space is an
        // ordinary allocation error rather than a fault when touching a view.
        let bytes = bytes as i64;
        // SAFETY: FILE_ALLOCATION_INFO is a single LARGE_INTEGER. The handle
        // has write access and there is no live view of this new file yet.
        if unsafe { SetFileInformationByHandle(file.as_raw_handle(), FILE_ALLOCATION_INFO,
            (&bytes as *const i64).cast(), std::mem::size_of::<i64>() as u32) } == 0
        {
            return Err(io::Error::last_os_error());
        }
        file.set_len(bytes as u64)?;
        // SAFETY: a private file opened with no sharing, fixed length, and one
        // shared writable (not copy-on-write) view owned by this Extent.
        let view = unsafe { MmapOptions::new().len(bytes as usize).map_mut(&file) }?;
        Ok(Self { view, _file: file })
    }
}

/// Grow by fixed extents because Windows cannot extend a live mapped file.
/// Bound the last extent by the admitted page count, dropping all extents
/// when the request finishes. No file, mapping or disk allocation at admission.
pub(super) struct FilePages {
    dir: Arc<Path>,
    page_bytes: usize,
    limit_pages: usize,
    extents: Vec<Extent>,
}

impl FilePages {
    pub(super) fn new(dir: Arc<Path>, page_bytes: usize, limit_pages: usize) -> Self {
        Self { dir, page_bytes, limit_pages, extents: Vec::new() }
    }

    pub(super) fn bytes(&self) -> usize {
        (self.extents.len() * PAGES_PER_EXTENT).min(self.limit_pages) * self.page_bytes
    }

    fn offset(&self, page: usize) -> usize { (page % PAGES_PER_EXTENT) * self.page_bytes }

    pub(super) fn page(&self, page: usize) -> &[u8] {
        let offset = self.offset(page);
        &self.extents[page / PAGES_PER_EXTENT].view[offset..][..self.page_bytes]
    }

    pub(super) fn page_mut(&mut self, page: usize) -> Result<&mut [u8], String> {
        if page >= self.limit_pages { return Err("QSA file KV exceeded its admitted layer length".into()); }
        let extent = page / PAGES_PER_EXTENT;
        if extent == self.extents.len() {
            self.extents.try_reserve(1).map_err(|e| format!("QSA file extent table: {e}"))?;
            let pages = PAGES_PER_EXTENT.min(self.limit_pages - extent * PAGES_PER_EXTENT);
            self.extents.push(Extent::new(&self.dir, pages * self.page_bytes)?);
        }
        let offset = self.offset(page);
        Ok(&mut self.extents[extent].view[offset..][..self.page_bytes])
    }
}
