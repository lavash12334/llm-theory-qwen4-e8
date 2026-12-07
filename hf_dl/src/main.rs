use clap::Parser;
use futures_util::StreamExt;
use reqwest::header::{AUTHORIZATION, CONTENT_LENGTH, CONTENT_RANGE, RANGE, USER_AGENT};
use reqwest::{Client, redirect::Policy};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

#[cfg(windows)]
use std::os::windows::fs::FileExt;

#[derive(Parser, Debug)]
#[command(name = "hf_dl", about = "Fast multi-connection Hugging Face shard downloader for VPN split-tunneling")]
struct Args {
    /// Hugging Face repo ID (e.g. Qwen/Qwen4-35B-A3B)
    #[arg(long)]
    repo: Option<String>,

    /// File path inside the repo (e.g. model-00002-of-00033.safetensors)
    #[arg(long)]
    file: Option<String>,

    /// Git revision (branch/tag/commit)
    #[arg(long, default_value = "main")]
    revision: String,

    /// Direct URL (alternative to --repo + --file)
    #[arg(long)]
    url: Option<String>,

    /// Output file path
    #[arg(long, short)]
    out: PathBuf,

    /// Hugging Face token (falls back to HF_TOKEN env or ~/.cache/huggingface/token)
    #[arg(long)]
    token: Option<String>,

    /// HF endpoint base URL (falls back to HF_ENDPOINT env or https://huggingface.co)
    #[arg(long)]
    endpoint: Option<String>,

    /// Number of concurrent Range connections
    #[arg(long, short = 'w', default_value_t = 8)]
    workers: usize,

    /// Chunk size in MiB per Range request
    #[arg(long, default_value_t = 16)]
    chunk_mib: u64,

    /// Max retries per chunk
    #[arg(long, default_value_t = 6)]
    retries: usize,

    /// Max download speed in MiB/s (0 = unlimited; e.g. 7.5 for ~70% of 100Mbps)
    #[arg(long, default_value_t = 0.0)]
    max_mib_s: f64,
}

struct RateLimiter {
    bytes_per_sec: f64,
    burst: f64,
    state: tokio::sync::Mutex<(f64, Instant)>,
}

impl RateLimiter {
    fn new(max_mib_s: f64) -> Option<Arc<Self>> {
        if max_mib_s <= 0.0 {
            return None;
        }
        let bps = max_mib_s * 1024.0 * 1024.0;
        let burst = (bps * 0.25).max(65536.0);
        Some(Arc::new(Self {
            bytes_per_sec: bps,
            burst,
            state: tokio::sync::Mutex::new((burst, Instant::now())),
        }))
    }

    async fn acquire(&self, bytes: u64) {
        let need = bytes as f64;
        let sleep_dur = {
            let mut guard = self.state.lock().await;
            let now = Instant::now();
            let elapsed = now.duration_since(guard.1).as_secs_f64();
            guard.0 = (guard.0 + elapsed * self.bytes_per_sec).min(self.burst);
            guard.1 = now;
            if guard.0 >= need {
                guard.0 -= need;
                Duration::ZERO
            } else {
                guard.0 -= need;
                Duration::from_secs_f64((-guard.0) / self.bytes_per_sec)
            }
        };
        if !sleep_dur.is_zero() {
            tokio::time::sleep(sleep_dur).await;
        }
    }
}

fn load_hf_token(cli_token: Option<String>) -> Option<String> {
    if let Some(t) = cli_token {
        let t = t.trim().to_string();
        if !t.is_empty() {
            return Some(t);
        }
    }
    if let Ok(t) = std::env::var("HF_TOKEN") {
        let t = t.trim().to_string();
        if !t.is_empty() {
            return Some(t);
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        let token_path = PathBuf::from(home).join(".cache").join("huggingface").join("token");
        if let Ok(t) = fs::read_to_string(token_path) {
            let t = t.trim().to_string();
            if !t.is_empty() {
                return Some(t);
            }
        }
    }
    None
}

fn build_url(args: &Args) -> Result<String, String> {
    if let Some(u) = &args.url {
        return Ok(u.clone());
    }
    let repo = args.repo.as_deref().ok_or("Either --url or --repo + --file must be provided")?;
    let file = args.file.as_deref().ok_or("Either --url or --repo + --file must be provided")?;
    let endpoint = args
        .endpoint
        .clone()
        .or_else(|| std::env::var("HF_ENDPOINT").ok())
        .unwrap_or_else(|| "https://huggingface.co".to_string());
    let endpoint = endpoint.trim_end_matches('/');
    let file = file.trim_start_matches('/');
    Ok(format!("{}/{}/resolve/{}/{}", endpoint, repo, args.revision, file))
}

#[cfg(windows)]
fn write_at(file: &File, mut buf: &[u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        let n = file.seek_write(buf, offset)?;
        buf = &buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(not(windows))]
fn write_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(buf, offset)
}

async fn resolve_target(
    client: &Client,
    url: &str,
    token: Option<&str>,
) -> Result<(String, u64, bool), String> {
    // Follow redirects manually so we only send Authorization to the origin HF host
    // and can capture the final CDN/Xet URL + Content-Length.
    let mut current_url = url.to_string();
    for _ in 0..10 {
        let mut req = client.get(&current_url).header(RANGE, "bytes=0-0");
        if let Some(tok) = token {
            if current_url.contains("huggingface.co") || current_url.contains("hf-mirror.com") {
                req = req.header(AUTHORIZATION, format!("Bearer {}", tok));
            }
        }
        let resp = req.send().await.map_err(|e| format!("Probe request failed: {e}"))?;
        let status = resp.status();
        if status.is_redirection() {
            if let Some(loc) = resp.headers().get(reqwest::header::LOCATION) {
                let loc_str = loc.to_str().map_err(|e| e.to_string())?;
                current_url = if loc_str.starts_with("http") {
                    loc_str.to_string()
                } else {
                    let base = reqwest::Url::parse(&current_url).map_err(|e| e.to_string())?;
                    base.join(loc_str).map_err(|e| e.to_string())?.to_string()
                };
                continue;
            }
        }
        if !status.is_success() && status.as_u16() != 206 {
            return Err(format!("HTTP {} for {}", status, current_url));
        }

        if status.as_u16() == 206 {
            if let Some(cr) = resp.headers().get(CONTENT_RANGE) {
                if let Ok(cr_str) = cr.to_str() {
                    if let Some(total_str) = cr_str.rsplit('/').next() {
                        if let Ok(total) = total_str.parse::<u64>() {
                            return Ok((current_url, total, true));
                        }
                    }
                }
            }
        }

        let total = resp
            .headers()
            .get(CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        return Ok((current_url, total, false));
    }
    Err("Too many redirects".to_string())
}

async fn download_chunk(
    client: &Client,
    url: &str,
    start: u64,
    end: u64,
    file: Arc<File>,
    downloaded: Arc<AtomicU64>,
    retries: usize,
    limiter: Option<Arc<RateLimiter>>,
) -> Result<(), String> {
    let expected = end - start + 1;
    let mut attempt = 0usize;

    loop {
        let res: Result<(), String> = async {
            let resp = client
                .get(url)
                .header(RANGE, format!("bytes={}-{}", start, end))
                .send()
                .await
                .map_err(|e| format!("send error: {e}"))?;

            let status = resp.status();
            if status.as_u16() != 206 && !status.is_success() {
                return Err(format!("HTTP {status}"));
            }

            let mut stream = resp.bytes_stream();
            let mut offset = start;
            let mut written_here = 0u64;

            while let Some(item) = stream.next().await {
                let bytes = item.map_err(|e| format!("stream error: {e}"))?;
                let len = bytes.len() as u64;
                if let Some(lim) = &limiter {
                    lim.acquire(len).await;
                }
                let f = file.clone();
                let off = offset;
                let data = bytes.to_vec();
                tokio::task::spawn_blocking(move || write_at(&f, &data, off))
                    .await
                    .map_err(|e| format!("join error: {e}"))?
                    .map_err(|e| format!("disk write error: {e}"))?;
                offset += len;
                written_here += len;
                downloaded.fetch_add(len, Ordering::Relaxed);
            }

            if written_here != expected {
                // Roll back counter for this attempt before retrying
                downloaded.fetch_sub(written_here, Ordering::Relaxed);
                return Err(format!("incomplete chunk: got {written_here}, expected {expected}"));
            }
            Ok(())
        }
        .await;

        match res {
            Ok(()) => return Ok(()),
            Err(e) => {
                attempt += 1;
                if attempt > retries {
                    return Err(format!("Chunk {start}-{end} failed after {retries} retries: {e}"));
                }
                let backoff = Duration::from_millis((500 * (1 << attempt.min(5))) as u64);
                tokio::time::sleep(backoff).await;
            }
        }
    }
}

async fn download_single(
    client: &Client,
    url: &str,
    part_path: &Path,
    downloaded: Arc<AtomicU64>,
) -> Result<(), String> {
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("GET failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    let file = Arc::new(
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(part_path)
            .map_err(|e| format!("open failed: {e}"))?,
    );
    let mut stream = resp.bytes_stream();
    let mut offset = 0u64;
    while let Some(item) = stream.next().await {
        let bytes = item.map_err(|e| format!("stream error: {e}"))?;
        let len = bytes.len() as u64;
        let f = file.clone();
        let off = offset;
        let data = bytes.to_vec();
        tokio::task::spawn_blocking(move || write_at(&f, &data, off))
            .await
            .map_err(|e| format!("join error: {e}"))?
            .map_err(|e| format!("disk write error: {e}"))?;
        offset += len;
        downloaded.fetch_add(len, Ordering::Relaxed);
    }
    Ok(())
}

#[tokio::main]
async fn main() {
    let args = Args::parse();
    let url = match build_url(&args) {
        Ok(u) => u,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(2);
        }
    };
    let token = load_hf_token(args.token.clone());

    if let Some(parent) = args.out.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                eprintln!("Failed to create parent directory: {e}");
                std::process::exit(1);
            }
        }
    }

    let client = Client::builder()
        .redirect(Policy::none())
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(300))
        .tcp_nodelay(true)
        .build()
        .expect("Failed to build HTTP client");

    let t0 = Instant::now();
    let (final_url, total_size, supports_range) =
        match resolve_target(&client, &url, token.as_deref()).await {
            Ok(v) => v,
            Err(e) => {
                eprintln!("Failed to resolve target URL: {e}");
                std::process::exit(1);
            }
        };

    // Enable automatic redirects for actual data client (without auth headers)
    let dl_client = Client::builder()
        .redirect(Policy::limited(5))
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(300))
        .tcp_nodelay(true)
        .pool_max_idle_per_host(args.workers.max(4) * 2)
        .build()
        .expect("Failed to build download client");

    let part_path = PathBuf::from(format!("{}.part", args.out.display()));
    let downloaded = Arc::new(AtomicU64::new(0));
    let limiter = RateLimiter::new(args.max_mib_s);

    let dl_monitor = downloaded.clone();
    let monitor = tokio::spawn(async move {
        let mut last_bytes = 0u64;
        let mut last_t = Instant::now();
        loop {
            tokio::time::sleep(Duration::from_secs(2)).await;
            let cur = dl_monitor.load(Ordering::Relaxed);
            let dt = last_t.elapsed().as_secs_f64().max(0.001);
            let mbps = ((cur - last_bytes) as f64 / (1024.0 * 1024.0)) / dt;
            if total_size > 0 {
                let pct = (cur as f64 / total_size as f64) * 100.0;
                eprintln!(
                    "  [hf_dl] {:.1} / {:.1} MiB ({:.1}%) | {:.1} MiB/s",
                    cur as f64 / (1024.0 * 1024.0),
                    total_size as f64 / (1024.0 * 1024.0),
                    pct,
                    mbps
                );
            } else {
                eprintln!(
                    "  [hf_dl] {:.1} MiB | {:.1} MiB/s",
                    cur as f64 / (1024.0 * 1024.0),
                    mbps
                );
            }
            last_bytes = cur;
            last_t = Instant::now();
        }
    });

    if !supports_range || total_size == 0 {
        if let Err(e) = download_single(&dl_client, &final_url, &part_path, downloaded.clone()).await {
            monitor.abort();
            eprintln!("Download failed: {e}");
            std::process::exit(1);
        }
    } else {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&part_path)
            .expect("Failed to open .part file");
        file.set_len(total_size).expect("Failed to pre-allocate .part file");
        let file = Arc::new(file);

        let chunk_bytes = (args.chunk_mib.max(1)) * 1024 * 1024;
        let sem = Arc::new(Semaphore::new(args.workers.max(1)));
        let mut handles = Vec::new();
        let mut start = 0u64;
        while start < total_size {
            let end = (start + chunk_bytes - 1).min(total_size - 1);
            let permit = sem.clone().acquire_owned().await.unwrap();
            let c = dl_client.clone();
            let u = final_url.clone();
            let f = file.clone();
            let d = downloaded.clone();
            let r = args.retries;
            let lim = limiter.clone();
            handles.push(tokio::spawn(async move {
                let _p = permit;
                download_chunk(&c, &u, start, end, f, d, r, lim).await
            }));
            start = end + 1;
        }

        for h in handles {
            match h.await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    monitor.abort();
                    eprintln!("Download failed: {e}");
                    std::process::exit(1);
                }
                Err(e) => {
                    monitor.abort();
                    eprintln!("Task panicked: {e}");
                    std::process::exit(1);
                }
            }
        }
        let _ = file.sync_all();
    }

    monitor.abort();
    if args.out.exists() {
        let _ = fs::remove_file(&args.out);
    }
    if let Err(e) = fs::rename(&part_path, &args.out) {
        eprintln!("Failed to rename .part to output: {e}");
        std::process::exit(1);
    }

    let elapsed = t0.elapsed().as_secs_f64().max(0.001);
    let final_bytes = downloaded.load(Ordering::Relaxed);
    let avg_mbps = (final_bytes as f64 / (1024.0 * 1024.0)) / elapsed;
    eprintln!(
        "[hf_dl] Done: {} ({:.1} MiB in {:.1}s, avg {:.1} MiB/s)",
        args.out.display(),
        final_bytes as f64 / (1024.0 * 1024.0),
        elapsed,
        avg_mbps
    );
}
