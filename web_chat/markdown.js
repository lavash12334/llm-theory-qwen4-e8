// A small Markdown subset. All text goes through DOM text nodes, never HTML.
function el(tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
}

function inline(node, text) {
  const tokens = /`([^`\n]+)`|\*\*(.+?)\*\*|__(.+?)__|\*(\S(?:[^*\n]*?\S)?)\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g;
  let start = 0;
  for (const match of text.matchAll(tokens)) {
    node.append(text.slice(start, match.index));
    const [raw, code, bold, underlineBold, italic, label, href] = match;
    if (href) {
      try {
        const url = new URL(href);
        if (url.protocol !== 'https:' && url.protocol !== 'http:') throw new Error('Not an HTTP link');
        const a = el('a', label);
        a.href = url.href;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        node.append(a);
      } catch {
        node.append(raw);
      }
    } else {
      node.append(el(code !== undefined ? 'code' : italic !== undefined ? 'em' : 'strong', code ?? bold ?? underlineBold ?? italic));
    }
    start = match.index + raw.length;
  }
  node.append(text.slice(start));
  return node;
}

export function copyButton(text, label = 'Копировать') {
  const button = el('button', label);
  button.type = 'button';
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = 'Скопировано';
    } catch {
      button.textContent = 'Не удалось скопировать';
    }
    setTimeout(() => { button.textContent = label; }, 1500);
  });
  return button;
}

function codeBlock(language, text) {
  const block = el('div');
  block.className = 'code-block';
  const header = el('div');
  header.className = 'code-head';
  header.append(el('span', language || 'Код'), copyButton(text));
  const body = el('pre');
  body.tabIndex = 0;
  body.append(el('code', text));
  block.append(header, body);
  return block;
}

const fence = /^\s{0,3}(`{3,}|~{3,})\s*([^\s`~]*)/;
const strongHeading = /^\s{0,3}(#{1,6})\s+(.+)$/;
const listItem = /^\s{0,3}(?:([-+*])|(\d{1,9})[.)])\s+(.+)$/;
const quote = /^\s{0,3}>\s?(.*)$/;
const rule = /^\s{0,3}(?:-{3,}|\*{3,}|_{3,})\s*$/;
const tableRule = /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/;

function tableRow(tag, line) {
  const row = el('tr');
  for (const cell of line.trim().replace(/^\||\|$/g, '').split('|')) {
    row.append(inline(el(tag), cell.trim()));
  }
  return row;
}

export function markdown(text) {
  const result = document.createDocumentFragment();
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  const startsBlock = (i) => fence.test(lines[i]) || strongHeading.test(lines[i]) || listItem.test(lines[i])
    || quote.test(lines[i]) || rule.test(lines[i]) || (lines[i].includes('|') && tableRule.test(lines[i + 1] ?? ''));
  let i = 0;
  while (i < lines.length) {
    const line = lines[i++];
    if (!line.trim()) continue;
    const f = line.match(fence);
    const h = line.match(strongHeading);
    const item = line.match(listItem);
    if (f) {
      const code = [];
      const close = new RegExp(`^\\s{0,3}${f[1][0]}{${f[1].length},}\\s*$`);
      while (i < lines.length && !close.test(lines[i])) code.push(lines[i++]);
      if (i < lines.length) i++;
      result.append(codeBlock(f[2], code.join('\n')));
    } else if (h) {
      result.append(inline(el(`h${Math.min(h[1].length + 1, 4)}`), h[2]));
    } else if (rule.test(line)) {
      result.append(el('hr'));
    } else if (item) {
      const list = el(item[2] ? 'ol' : 'ul');
      if (item[2]) list.start = Number(item[2]);
      let next = item;
      do {
        list.append(inline(el('li'), next[3]));
        next = lines[i]?.match(listItem);
        if (!next || Boolean(next[2]) !== Boolean(item[2])) break;
        i++;
      } while (true);
      result.append(list);
    } else if (quote.test(line)) {
      const block = el('blockquote');
      block.append(inline(el('div'), line.match(quote)[1]));
      while (i < lines.length && quote.test(lines[i])) block.append(inline(el('div'), lines[i++].match(quote)[1]));
      result.append(block);
    } else if (line.includes('|') && tableRule.test(lines[i] ?? '')) {
      i++;
      const wrap = el('div');
      wrap.className = 'table-wrap';
      const table = el('table');
      table.createTHead().append(tableRow('th', line));
      const body = table.createTBody();
      while (i < lines.length && lines[i].includes('|')) body.append(tableRow('td', lines[i++]));
      wrap.append(table);
      result.append(wrap);
    } else {
      const para = inline(el('p'), line);
      while (i < lines.length && lines[i].trim() && !startsBlock(i)) {
        para.append(el('br'));
        inline(para, lines[i++]);
      }
      result.append(para);
    }
  }
  return result;
}
