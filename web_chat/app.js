import { copyButton, markdown } from './markdown.js';

const $ = (id) => document.getElementById(id);
const message = $('message');
const memory = $('memory');
const modelSelect = $('model-select');
const contextSelect = $('context-select');
const reasoningEffort = $('reasoning-effort');
const effortPills = Array.from(document.querySelectorAll('.effort-pill'));
const toolsEnabled = $('tools-enabled');
const toolsAuto = $('tools-auto');
const toolsAutoWrap = $('tools-auto-wrap');
const scrollArea = $('scroll-area');
const conversation = $('conversation');
const storeKey = 'qwen-local-chat-v1';
const utf8 = new TextEncoder();
const number = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 1 });
const states = {
  unknown: 'Проверяем движок', idle: 'Модель не загружена', external: 'Видеокарта занята',
  ready: 'Модель загружена', loading: 'Загрузка модели', running: 'Qwen отвечает',
  unloading: 'Выгрузка модели', unavailable: 'Движок недоступен',
};
const finishes = {
  stop: 'Завершён', context: 'Окно контекста заполнено', length: 'Ответ остановился на лимите',
  answer_limit: 'Достигнут предел длины одной реплики',
};
let state = 'unknown';
let context = null;
let qsa = false;
let bodyLimit = 512 * 1024; // HTTP payload bytes, not tokens.
let pending = null;
let unloading = false;
let previewRevision = 0;
let previewTimer;
let statusRevision = 0;

function readStore() {
  try {
    return JSON.parse(localStorage.getItem(storeKey)) || {};
  } catch {
    return {};
  }
}

const saved = readStore();
const turns = Array.isArray(saved.turns) ? saved.turns.filter((t) => t?.reply?.plan && typeof t.question === 'string' && typeof t.reply.answer === 'string') : [];
memory.value = typeof saved.memory === 'string' ? saved.memory : '';
const validEfforts = ['off', 'low', 'high', 'xhigh'];
const initialEffort = validEfforts.includes(saved.reasoningEffort)
  ? saved.reasoningEffort
  : (typeof saved.thinking === 'boolean' ? (saved.thinking ? 'low' : 'off') : 'low');

function applyEffort(value) {
  const effort = validEfforts.includes(value) ? value : 'low';
  reasoningEffort.value = effort;
  for (const pill of effortPills) {
    pill.classList.toggle('is-active', pill.dataset.effort === effort);
  }
}

applyEffort(initialEffort);
toolsEnabled.checked = Boolean(saved.toolsEnabled);
toolsAuto.checked = Boolean(saved.toolsAuto);
if (memory.value) $('memory-panel').open = true;

function save() {
  try {
    localStorage.setItem(storeKey, JSON.stringify({ turns, memory: memory.value,
      reasoningEffort: reasoningEffort.value, thinking: reasoningEffort.value !== 'off',
      toolsEnabled: toolsEnabled.checked, toolsAuto: toolsAuto.checked }));
  } catch {
    // Chat still works in memory if browser storage is unavailable or full.
  }
}

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function error(text = '') {
  const element = $('error');
  element.textContent = text;
  element.hidden = !text;
}

function post(data) {
  return {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data),
  };
}

async function readJson(response) {
  const value = await response.json();
  if (!response.ok) throw Object.assign(new Error(value.error || 'Ошибка локального сервера.'), { info: value });
  return value;
}

async function api(path, data) {
  return readJson(await fetch(`/api/${path}`, data === undefined ? undefined : post(data)));
}

async function streamChat(data, onUpdate) {
  const response = await fetch('/api/chat/stream', post(data));
  if (!response.ok) return readJson(response);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      let newline;
      while ((newline = buffer.indexOf('\n')) !== -1) {
        const event = JSON.parse(buffer.slice(0, newline));
        buffer = buffer.slice(newline + 1);
        if (['update', 'tool_call', 'tool_approval', 'tool_result', 'round_reset'].includes(event.event)) onUpdate(event);
        if (event.event === 'done') return event.reply;
        if (event.event === 'error') throw Object.assign(new Error(event.error), { info: event });
      }
    }
    const info = { error: 'Поток прервался до конца ответа. Попробуй ещё раз.' };
    throw Object.assign(new Error(info.error), { info });
  } finally {
    reader.releaseLock();
  }
}

function syncControls() {
  const busy = Boolean(pending || unloading);
  $('send').disabled = busy || !message.value.trim();
  $('unload').disabled = busy || state !== 'ready';
  $('new-chat').disabled = busy;
  reasoningEffort.disabled = busy;
  toolsEnabled.disabled = busy;
  toolsAuto.disabled = busy || !toolsEnabled.checked;
  toolsAutoWrap.hidden = !toolsEnabled.checked;
  modelSelect.disabled = busy || modelSelect.options.length <= 1;
  contextSelect.disabled = busy;
  for (const pill of effortPills) pill.disabled = busy;
  message.readOnly = busy;
}

function setStatus(next) {
  state = Object.hasOwn(states, next) ? next : 'unavailable';
  $('engine-status').dataset.state = state;
  $('engine-label').textContent = states[state];
  $('gpu-notice').hidden = state !== 'external' || Boolean(pending);
  syncControls();
}

function setContext(value) {
  if (!Number.isInteger(value) || value <= 0) return;
  context = value;
  $('window-size').textContent = number.format(value);
  $('budget-meter').max = value;
}

async function refreshStatus() {
  const revision = ++statusRevision;
  try {
    const status = await api('status');
    if (revision !== statusRevision) return;
    setContext(status.context);
    qsa = status.qsa === true;
    $('qsa-badge').hidden = !qsa;
    $('qsa-pill').hidden = !qsa;
    if (Array.isArray(status.models)) {
      const current = status.model || '';
      const opts = status.models.map((m) => `<option value="${m.id}">${m.label}</option>`).join('');
      if (modelSelect.dataset.sig !== opts) {
        modelSelect.innerHTML = opts;
        modelSelect.dataset.sig = opts;
      }
      if (current) modelSelect.value = current;
      const picked = status.models.find((m) => m.id === current);
      if (picked) $('active-model-name').textContent = picked.id.includes('uncensored') ? 'Qwen4-35B-A3B · Uncensored' : 'Qwen4-35B-A3B';
    }
    if (status.context && [...contextSelect.options].some((o) => Number(o.value) === status.context)) {
      contextSelect.value = String(status.context);
    }
    if (Number.isInteger(status.text_limit)) message.maxLength = status.text_limit;
    if (Number.isInteger(status.body_limit)) bodyLimit = status.body_limit;
    setStatus(status.state);
    if (!pending && !message.value.trim()) showBudget(turns.at(-1)?.reply.plan);
  } catch {
    if (revision === statusRevision) setStatus('unavailable');
  }
}

function pluralTurns(count) {
  const tail = count % 100;
  if (tail >= 11 && tail <= 14) return `${count} ходов`;
  const last = count % 10;
  return `${count} ${last === 1 ? 'ход' : last >= 2 && last <= 4 ? 'хода' : 'ходов'}`;
}

function showBudget(plan, draft = false) {
  $('budget-meter').value = plan?.prompt_tokens ?? 0;
  $('input-count').textContent = plan?.prompt_tokens ?? '—';
  $('answer-count').textContent = plan?.max_new_tokens ?? '—';
  const notes = [];
  if (plan?.dropped_turns) notes.push(`Вне контекста: ${pluralTurns(plan.dropped_turns)}. Они видны в чате.`);
  const extra = $('budget-extra');
  extra.textContent = notes.join(' ');
  extra.hidden = !notes.length;
  $('inline-budget').textContent = plan ? `${plan.prompt_tokens} вх · до ${plan.max_new_tokens} отв`
    : context ? `Окно ${number.format(context)} ток.` : 'Окно —';
}

function makePayload(question, continuing = false) {
  const end = turns.length - Number(continuing);
  const history = [];
  const effort = continuing
    ? (turns.at(-1).reply.reasoning_effort || (turns.at(-1).reply.thinking ? 'low' : 'off'))
    : reasoningEffort.value;
  const data = { message: question, memory: memory.value, reserve: 192, history,
    continue_ids: continuing ? turns.at(-1).reply.answer_ids : [],
    reasoning_effort: effort,
    thinking: effort !== 'off',
    tools: toolsEnabled.checked,
    auto_approve: toolsAuto.checked,
    kv_host: false };
  let bytes = utf8.encode(JSON.stringify(data)).length;
  const limit = bodyLimit;
  for (let i = end - 1; i >= Math.max(0, end - 32); i--) {
    const previous = turns[i];
    if (previous.reply.answer.length > message.maxLength || previous.question.length > message.maxLength) break;
    const pair = [previous.question, previous.reply.answer];
    bytes += utf8.encode(JSON.stringify(pair)).length + Number(history.length > 0);
    if (bytes > limit) break;
    history.unshift(pair);
  }
  return {
    data,
    omitted: end - history.length,
  };
}

function planWithOffset(plan, omitted) {
  return { ...plan, dropped_turns: plan.dropped_turns + omitted };
}

function preview() {
  clearTimeout(previewTimer);
  const revision = ++previewRevision;
  if (pending) return;
  const question = message.value;
  if (!question.trim()) {
    showBudget(turns.at(-1)?.reply.plan);
    return;
  }
  previewTimer = setTimeout(async () => {
    const { data, omitted } = makePayload(question);
    try {
      const plan = await api('plan', data);
      if (revision === previewRevision) {
        setContext(plan.context);
        showBudget(planWithOffset(plan, omitted), true);
      }
    } catch (cause) {
      if (revision !== previewRevision) return;
      const count = cause.info?.prompt_tokens;
      showBudget(count ? { prompt_tokens: count, max_new_tokens: 0 } : null, true);
      if (cause.info) error(cause.message);
    }
  }, 180);
}

function renderTranscript({ follow = false } = {}) {
  const isNewPending = pending && !pending.continuing;
  $('welcome').hidden = Boolean(turns.length || pending);
  conversation.hidden = !turns.length && !pending;
  conversation.replaceChildren();
  const dropped = turns.at(-1)?.reply.plan.dropped_turns || 0;
  for (let i = 0; i < turns.length; i++) {
    const last = i === turns.length - 1;
    conversation.append(renderTurn(turns[i].question, turns[i].reply, last, i < dropped, last && pending?.continuing));
  }
  if (isNewPending) conversation.append(renderTurn(pending.question, null, true, false, true));
  if (follow) scrollArea.scrollTop = scrollArea.scrollHeight;
}

function reasoningBlock(text, live = false, open = false) {
  const details = node('details', undefined, 'reasoning');
  const content = node('div', live ? text : undefined, live ? 'live-text' : 'markdown');
  if (!live) content.append(markdown(text));
  details.open = open;
  details.append(node('summary', 'Рассуждение Qwen'), content);
  return { details, content };
}

function renderLive(body, reply) {
  const toolsBox = node('div', undefined, 'tool-list');
  toolsBox.hidden = true;
  const reasoning = reasoningBlock(reply?.reasoning ?? '', true, true);
  const answer = node('div', reply?.answer ?? '', 'live-text');
  const item = node('div', undefined, 'pending-text');
  const label = node('span', pending.cold ? 'Загружаем веса…' : 'Обрабатываем запрос…');
  const dots = node('span', '● ● ●', 'pending-dots');
  dots.setAttribute('aria-hidden', 'true');
  item.setAttribute('role', 'status');
  item.append(dots, label);
  reasoning.details.hidden = !reply?.reasoning;
  answer.hidden = !reply?.answer;
  body.append(toolsBox, reasoning.details, answer, item);
  pending.live = { toolsBox, reasoning, answer, label };
}

function formatToolCall(name, args) {
  const short = JSON.stringify(args || {});
  return `${name}(${short.length > 140 ? short.slice(0, 140) + '…' : short})`;
}

function updateLive(event, start) {
  const follow = scrollArea.scrollHeight - scrollArea.clientHeight - scrollArea.scrollTop < 80;
  if (pending.ttft === null) {
    pending.ttft = performance.now() - start;
    setStatus('running');
  }
  const { toolsBox, reasoning, answer, label } = pending.live;
  if (event.event === 'tool_call') {
    toolsBox.hidden = false;
    const card = node('div', formatToolCall(event.name, event.arguments), 'tool-card');
    toolsBox.append(card);
    label.textContent = `Вызов: ${event.name}…`;
  } else if (event.event === 'tool_approval') {
    toolsBox.hidden = false;
    const box = node('div', undefined, 'tool-approval');
    const title = node('div', `Разрешить ${formatToolCall(event.name, event.arguments)}?`, 'tool-approval-title');
    const actions = node('div', undefined, 'tool-approval-actions');
    const allow = node('button', 'Разрешить', 'tool-btn tool-btn-allow');
    const deny = node('button', 'Отклонить', 'tool-btn tool-btn-deny');
    allow.type = deny.type = 'button';
    const respond = async (approved) => {
      allow.disabled = deny.disabled = true;
      await api('tool_approve', { approval_id: event.approval_id, approved });
      box.classList.add(approved ? 'is-approved' : 'is-denied');
      actions.replaceChildren(node('span', approved ? 'Разрешено' : 'Отклонено', 'tool-decision'));
    };
    allow.addEventListener('click', () => respond(true));
    deny.addEventListener('click', () => respond(false));
    actions.append(allow, deny);
    box.append(title, actions);
    toolsBox.append(box);
    label.textContent = `Ожидаю подтверждения: ${event.name}`;
  } else if (event.event === 'tool_result') {
    toolsBox.hidden = false;
    const det = node('details', undefined, 'tool-result');
    det.append(node('summary', `Результат ${event.name}${event.approved === false ? ' (отклонено)' : ''}`));
    det.append(node('pre', event.result || '(пусто)'));
    toolsBox.append(det);
    label.textContent = 'Анализирую результат…';
  } else if (event.event === 'round_reset') {
    pending.answer = '';
    pending.reasoning = '';
    answer.textContent = '';
    answer.hidden = true;
    reasoning.content.textContent = '';
    reasoning.details.hidden = true;
  } else {
    for (const [key, element, wrapper] of [['answer', answer, answer], ['reasoning', reasoning.content, reasoning.details]]) {
      if (typeof event[key] === 'string') pending[key] = event[key];
      else if (typeof event[`${key}_delta`] === 'string') pending[key] += event[`${key}_delta`];
      if (element.textContent !== pending[key]) element.textContent = pending[key];
      wrapper.hidden = !pending[key];
    }
    const phase = event.thinking_open ? 'Qwen рассуждает…' : 'Qwen отвечает…';
    if (label.textContent !== phase) label.textContent = phase;
  }
  if (follow) scrollArea.scrollTop = scrollArea.scrollHeight;
}

function renderTurn(question, reply, last, omitted, waiting) {
  const turn = node('article', undefined, 'turn');
  turn.append(node('div', question, 'user-message'));
  if (omitted) turn.append(node('p', 'Не вошёл в последний запрос', 'history-tag'));

  const assistant = node('div', undefined, 'assistant-message');
  const avatar = node('div', 'Q', 'assistant-avatar');
  avatar.setAttribute('aria-hidden', 'true');
  const body = node('div');
  body.append(node('p', 'Qwen4', 'assistant-name'));
  assistant.append(avatar, body);
  turn.append(assistant);

  if (waiting) {
    renderLive(body, reply);
    return turn;
  }
  if (reply) {
    if (Array.isArray(reply.tool_events) && reply.tool_events.length) {
      const box = node('div', undefined, 'tool-list');
      for (const te of reply.tool_events) {
        const det = node('details', undefined, 'tool-result');
        det.append(node('summary', `${formatToolCall(te.name, te.arguments)}${te.approved === false ? ' · отклонено' : ''}`));
        det.append(node('pre', te.result || '(пусто)'));
        box.append(det);
      }
      body.append(box);
    }
    if (reply.reasoning?.trim()) body.append(reasoningBlock(reply.reasoning, false, !reply.answer.trim()).details);
    const article = node('div', undefined, 'markdown');
    if (reply.answer.trim()) article.append(markdown(reply.answer));
    else article.append(node('p', reply.thinking_open ? 'Модель не успела перейти к ответу.' : 'Модель не выдала видимого текста.'));
    body.append(article);
    const meta = node('div', undefined, 'reply-meta');
    if (typeof reply.decode_tps === 'number') {
      const speed = node('span', `${number.format(reply.decode_tps)} ток/с`, 'metric');
      speed.title = 'Скорость генерации без обработки промпта и первого токена';
      meta.append(speed);
    }
    if (typeof reply.ttft_ms === 'number') {
      const ttft = node('span', `Первый токен: ${number.format(reply.ttft_ms / 1000)} с`, 'metric');
      ttft.title = 'От отправки до первого подтверждённого токена, с загрузкой весов при холодном старте';
      meta.append(ttft);
    }
    const count = node('span', `${reply.generated_tokens} ток.`, 'metric');
    count.title = 'Токены последнего фрагмента ответа';
    meta.append(count, node('span', finishes[reply.finish] ?? ''));
    if (reply.answer.trim()) {
      const copy = copyButton(reply.answer);
      copy.className = 'reply-action';
      meta.append(copy);
    }
    body.append(meta);
    if (reply.plan.rolled_tokens || reply.plan.shortened_question) {
      body.append(node('p', reply.plan.shortened_question
        ? 'Продолжено по концу ответа и сокращённому исходному вопросу; весь текст сохранён здесь.'
        : 'Продолжено по концу ответа: его начало не помещалось в контекст.', 'continues-note'));
    }
    if (last && !pending && ['context', 'length'].includes(reply.finish) && reply.answer_ids?.length) {
      const row = node('div', undefined, 'continue-row');
      const button = node('button', 'Продолжить', 'continue-btn');
      button.type = 'button';
      button.addEventListener('click', () => run(question, true));
      row.append(button, node('p', 'Если окно заполнено, модель увидит только конец ответа.', 'continues-note'));
      body.append(row);
    }
  }

  return turn;
}

async function run(question, continuing = false) {
  if (pending || unloading || !question.trim()) return;
  const { data, omitted } = makePayload(question, continuing);
  const cold = state !== 'ready';
  ++statusRevision;
  ++previewRevision;
  pending = { question, continuing, cold, ttft: null, answer: '', reasoning: '' };
  error();
  setStatus(cold ? 'loading' : 'running');
  renderTranscript({ follow: true });
  let ok = false;
  try {
    const start = performance.now();
    const reply = await streamChat(data, (event) => updateLive(event, start));
    reply.ttft_ms = pending.ttft;
    setContext(reply.plan.context);
    reply.plan = planWithOffset(reply.plan, omitted);
    if (continuing) {
      turns.at(-1).reply = reply;
    } else {
      if (turns.length) turns.at(-1).reply.answer_ids = [];
      turns.push({ question, reply });
      message.value = '';
    }
    save();
    ok = true;
  } catch (cause) {
    error(cause.info ? cause.message : 'Не удалось связаться с локальным сервером.');
  } finally {
    const nearBottom = scrollArea.scrollHeight - scrollArea.clientHeight - scrollArea.scrollTop < 80;
    pending = null;
    renderTranscript({ follow: nearBottom });
    syncControls();
    if (ok || !message.value.trim()) showBudget(turns.at(-1)?.reply.plan);
    await refreshStatus();
  }
}

$('composer').addEventListener('submit', (event) => {
  event.preventDefault();
  run(message.value);
});
message.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $('composer').requestSubmit();
  }
});
message.addEventListener('input', () => { error(); syncControls(); preview(); });
for (const setting of [memory, reasoningEffort]) {
  setting.addEventListener('input', () => {
    if (setting === reasoningEffort) applyEffort(reasoningEffort.value);
    save(); error(); preview();
  });
}
for (const toggle of [toolsEnabled, toolsAuto]) {
  toggle.addEventListener('change', () => { syncControls(); save(); preview(); });
}
for (const pill of effortPills) {
  pill.addEventListener('click', () => {
    if (pill.disabled) return;
    applyEffort(pill.dataset.effort);
    save(); error(); preview();
  });
}
async function reconfigureEngine(payload) {
  error();
  unloading = true;
  setStatus('unloading');
  try {
    const res = await api('configure', payload);
    setContext(res.context);
    qsa = res.qsa === true;
    $('qsa-badge').hidden = !qsa;
    $('qsa-pill').hidden = !qsa;
  } catch (cause) {
    error(cause.info ? cause.message : 'Не удалось изменить параметры движка.');
  } finally {
    unloading = false;
    await refreshStatus();
    preview();
  }
}
modelSelect.addEventListener('change', () => reconfigureEngine({ model: modelSelect.value }));
contextSelect.addEventListener('change', () => reconfigureEngine({ context: Number(contextSelect.value) }));

for (const button of document.querySelectorAll('.starter')) {
  button.addEventListener('click', () => {
    message.value = button.dataset.prompt;
    message.dispatchEvent(new Event('input'));
    message.focus();
  });
}

$('new-chat').addEventListener('click', () => {
  if (turns.length && !window.confirm('Начать новый чат? Текущая переписка будет очищена.')) return;
  turns.length = 0;
  message.value = '';
  save();
  error();
  syncControls();
  renderTranscript();
  preview();
  toggleSidebar(false);
  message.focus();
});

$('refresh-status').addEventListener('click', refreshStatus);
$('unload').addEventListener('click', async () => {
  error();
  unloading = true;
  setStatus('unloading');
  try {
    await api('unload', {});
  } catch (cause) {
    error(cause.info ? cause.message : 'Не удалось связаться с локальным сервером.');
  } finally {
    unloading = false;
    await refreshStatus();
  }
});

function toggleSidebar(open) {
  const desktop = !matchMedia('(max-width: 720px)').matches;
  const wasOpen = $('sidebar').classList.contains('is-open');
  $('sidebar').classList.toggle('is-open', open && !desktop);
  $('scrim').hidden = !open || desktop;
  $('open-sidebar').setAttribute('aria-expanded', String(open && !desktop));
  if (open && !desktop) $('close-sidebar').focus();
  if (wasOpen && !open && !desktop) $('open-sidebar').focus();
}
$('open-sidebar').addEventListener('click', () => toggleSidebar(true));
$('close-sidebar').addEventListener('click', () => toggleSidebar(false));
$('scrim').addEventListener('click', () => toggleSidebar(false));
document.addEventListener('keydown', (event) => { if (event.key === 'Escape') toggleSidebar(false); });
matchMedia('(max-width: 720px)').addEventListener('change', () => toggleSidebar(false));

renderTranscript({ follow: true });
showBudget(turns.at(-1)?.reply.plan);
refreshStatus();
