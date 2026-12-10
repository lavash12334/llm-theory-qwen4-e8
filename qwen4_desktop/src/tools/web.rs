use anyhow::{Context as _, Result, bail, ensure};
use scraper::{ElementRef, Html, Selector};
use std::{
    io::Read as _,
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    sync::{LazyLock, atomic::AtomicBool},
    time::{Duration, Instant},
};
use ureq::{
    Agent, Error,
    config::Config,
    http::{Uri, header},
    tls::{RootCerts, TlsConfig, TlsProvider},
    unversioned::{
        resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver},
        transport::{DefaultConnector, NextTimeout},
    },
};
use url::{Host, Url};

const DDG: &str = "https://html.duckduckgo.com/html/";
const MAX_RESPONSE: u64 = 512 * 1024;
const WEB_TIMEOUT: Duration = Duration::from_secs(12);

pub(super) fn validated_url(raw: &str) -> Result<Url> {
    ensure!(
        raw.len() <= 4096 && !raw.chars().any(char::is_control),
        "Некорректный URL"
    );
    let mut url = Url::parse(raw).context("Требуется полный URL HTTP(S)")?;
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.username().is_empty()
            && url.password().is_none(),
        "Разрешены только публичные HTTP(S) URL без учётных данных"
    );
    ensure!(
        match url.host() {
            Some(Host::Ipv4(ip)) => public_v4(ip),
            Some(Host::Ipv6(ip)) => public_v6(ip),
            Some(Host::Domain(name)) => {
                let name = name.trim_end_matches('.');
                name.contains('.')
                    && ![".local", ".localhost", ".internal", ".onion", ".home.arpa"]
                        .iter()
                        .any(|suffix| name.ends_with(suffix))
            }
            None => false,
        },
        "Локальные и непубличные адреса запрещены"
    );
    url.set_fragment(None);
    Ok(url)
}

fn public_v4(ip: Ipv4Addr) -> bool {
    !matches!(
        ip.octets(),
        [0 | 10 | 127 | 224..=255, ..]
            | [100, 64..=127, ..]
            | [169, 254, ..]
            | [172, 16..=31, ..]
            | [192, 168, ..]
            | [192, 0, 0 | 2, _]
            | [192, 88, 99, _]
            | [198, 18 | 19, ..]
            | [198, 51, 100, _]
            | [203, 0, 113, _]
    )
}

fn public_v6(ip: Ipv6Addr) -> bool {
    let [first, second, ..] = ip.segments();
    // Global unicast only; don't permit mapped or transition IPv4 addresses.
    first & 0xe000 == 0x2000
        && first != 0x2002
        && first != 0x3fff
        && !(first == 0x2001 && (second < 0x200 || second == 0x0db8))
}

#[derive(Debug)]
struct PublicResolver;

impl Resolver for PublicResolver {
    fn resolve(
        &self,
        uri: &Uri,
        config: &Config,
        timeout: NextTimeout,
    ) -> Result<ResolvedSocketAddrs, Error> {
        let addresses = DefaultResolver::default().resolve(uri, config, timeout)?;
        if addresses.iter().any(|addr| !match addr.ip() {
            IpAddr::V4(ip) => public_v4(ip),
            IpAddr::V6(ip) => public_v6(ip),
        }) {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "DNS вернул непубличный адрес",
            )));
        }
        Ok(addresses) // ureq connects to these addresses without a second DNS lookup.
    }
}

fn agent() -> Agent {
    let config = Config::builder().proxy(None).max_redirects(0)
        .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36")
        .timeout_global(Some(WEB_TIMEOUT))
        .tls_config(TlsConfig::builder().provider(TlsProvider::NativeTls).root_certs(RootCerts::PlatformVerifier).build()).build();
    Agent::with_parts(config, DefaultConnector::new(), PublicResolver)
}

fn retrieve(mut url: Url, cancel: &AtomicBool) -> Result<(String, bool)> {
    let agent = agent();
    let deadline = Instant::now() + WEB_TIMEOUT;
    for _ in 0..=3 {
        super::check_cancel(cancel)?;
        let budget = deadline.saturating_duration_since(Instant::now());
        ensure!(!budget.is_zero(), "Истекло время HTTP-запроса");
        let response = agent
            .get(url.as_str())
            .config()
            .timeout_global(Some(budget))
            .build()
            .call()?;
        if response.status().is_redirection() {
            let location = response
                .headers()
                .get(header::LOCATION)
                .context("Перенаправление без Location")?
                .to_str()?;
            url = validated_url(url.join(location)?.as_str())?;
            continue;
        }
        ensure!(response.status().is_success(), "HTTP {}", response.status());
        let media = response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|h| h.to_str().ok())
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        ensure!(
            media.is_empty()
                || media.starts_with("text/")
                || media.ends_with("json")
                || media.ends_with("xml"),
            "Неподдерживаемый Content-Type: {media}"
        );
        let mut bytes = Vec::new();
        response
            .into_body()
            .into_reader()
            .take(MAX_RESPONSE)
            .read_to_end(&mut bytes)?;
        super::check_cancel(cancel)?;
        let body = String::from_utf8_lossy(&bytes).into_owned();
        let html = media == "text/html"
            || media == "application/xhtml+xml"
            || (media.is_empty() && body.trim_start().starts_with('<'));
        return Ok((body, html));
    }
    bail!("Слишком много перенаправлений")
}

pub(super) fn fetch(url: Url, chars: usize, cancel: &AtomicBool) -> Result<String> {
    let (body, is_html) = retrieve(url, cancel)?;
    let text = if is_html {
        extract_page(&body)
    } else {
        body.trim().to_owned()
    };
    Ok(if text.is_empty() {
        "(empty page)".into()
    } else {
        super::shorten(&text, chars)
    })
}

pub(super) fn search(query: &str, limit: usize, cancel: &AtomicBool) -> Result<String> {
    let mut url = Url::parse(DDG)?;
    url.query_pairs_mut().append_pair("q", query.trim());
    let (body, _) = retrieve(url, cancel)?;
    let rows = extract_search(&body, limit);
    Ok(if rows.is_empty() {
        format!("DuckDuckGo did not return results for: {query}")
    } else {
        super::shorten(&rows.join("\n\n"), 12_000)
    })
}

fn extract_search(body: &str, limit: usize) -> Vec<String> {
    static ROW: LazyLock<Selector> = LazyLock::new(|| Selector::parse(".result").unwrap());
    static LINK: LazyLock<Selector> =
        LazyLock::new(|| Selector::parse("a.result__a[href]").unwrap());
    static SNIPPET: LazyLock<Selector> =
        LazyLock::new(|| Selector::parse(".result__snippet").unwrap());
    let document = Html::parse_document(body);
    let home = Url::parse(DDG).unwrap();
    document
        .select(&ROW)
        .filter_map(|row| {
            let link = row.select(&LINK).next()?;
            let url = home.join(link.value().attr("href")?).ok()?;
            let target = if url
                .domain()
                .is_some_and(|d| d == "duckduckgo.com" || d.ends_with(".duckduckgo.com"))
                && url.path().starts_with("/l/")
            {
                validated_url(&url.query_pairs().find(|(k, _)| k == "uddg")?.1).ok()?
            } else {
                validated_url(url.as_str()).ok()?
            };
            let inline = |el: ElementRef<'_>| {
                el.text()
                    .collect::<String>()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            Some((
                inline(link),
                target,
                row.select(&SNIPPET).next().map(inline).unwrap_or_default(),
            ))
        })
        .take(limit)
        .enumerate()
        .map(|(i, (title, target, snippet))| {
            format!("{}. {title}\n   URL: {target}\n   {snippet}", i + 1)
        })
        .collect()
}

fn extract_page(body: &str) -> String {
    static CONTENT: LazyLock<[Selector; 3]> = LazyLock::new(|| {
        ["main", "article", "body"].map(|selector| Selector::parse(selector).unwrap())
    });
    let doc = Html::parse_document(body);
    let root = CONTENT
        .iter()
        .find_map(|selector| doc.select(selector).next())
        .unwrap_or_else(|| doc.root_element());
    root.descendants()
        .filter_map(|node| {
            let text = node.value().as_text()?;
            if node.ancestors().filter_map(ElementRef::wrap).any(|el| {
                matches!(
                    el.value().name(),
                    "script" | "style" | "svg" | "noscript" | "template"
                )
            }) {
                return None;
            }
            Some(text.split_whitespace())
        })
        .flatten()
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transport_refuses_loopback_even_if_called_without_the_url_validator() {
        let error = agent().get("http://127.0.0.1:65530/").call().unwrap_err();
        assert!(
            matches!(error, Error::Io(err) if err.kind() == std::io::ErrorKind::PermissionDenied)
        );
    }

    #[test]
    #[ignore = "requires public HTTPS and an available DuckDuckGo endpoint"]
    fn live_public_http_tools() {
        let cancel = AtomicBool::new(false);
        let text = fetch(
            validated_url("https://www.rust-lang.org/").unwrap(),
            500,
            &cancel,
        )
        .unwrap();
        assert!(text.to_ascii_lowercase().contains("rust"), "{text:?}");
        let results = search("Rust programming language rust-lang", 3, &cancel).unwrap();
        assert!(results.contains("URL: "), "{results}");
    }

    #[test]
    fn rejects_local_and_non_web_destinations_after_url_normalization() {
        for address in [
            "file:///C:/data.txt",
            "http://localhost./",
            "http://2130706433",
            "http://127.1/",
            "http://[::ffff:127.0.0.1]/",
            "http://169.254.169.254/",
            "http://[2002:7f00:1::]/",
            "http://user:pwd@example.org/",
            "http://dev.local/",
        ] {
            assert!(validated_url(address).is_err(), "accepted {address}");
        }
        assert!(validated_url("https://example.org/путь").is_ok());
        assert!(validated_url("https://[2606:4700:4700::1111]/").is_ok());
    }

    #[test]
    fn extracts_result_urls_snippets_and_readable_page_text() {
        let rows = extract_search(
            r#"<div class="result"><a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2F" class="result__a">A &amp; Б</a><div class="result__snippet">Word <b>two</b></div></div>"#,
            1,
        );
        assert_eq!(
            rows,
            ["1. A & Б\n   URL: https://example.org/\n   Word two"]
        );
        assert_eq!(
            extract_page(
                "<body><main> Текст <script>bad()</script> страницы &amp; данные </main></body>"
            ),
            "Текст страницы & данные"
        );
    }
}
