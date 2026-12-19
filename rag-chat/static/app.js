const chat = document.getElementById('chat');
const chatForm = document.getElementById('chatForm');
const questionInput = document.getElementById('question');
const sendBtn = document.getElementById('sendBtn');
const addDocBtn = document.getElementById('addDocBtn');
const fileInput = document.getElementById('fileInput');
const reindexBtn = document.getElementById('reindexBtn');
const fileList = document.getElementById('fileList');
const chunkBadge = document.getElementById('chunkBadge');
const embedInfo = document.getElementById('embedInfo');
const headerInfo = document.getElementById('headerInfo');

const chatHistory = [];

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function scrollToBottom() {
  chat.scrollTop = chat.scrollHeight;
}

function addNote(text) {
  const div = document.createElement('div');
  div.className = 'msg note';
  div.textContent = text;
  chat.appendChild(div);
  scrollToBottom();
}

function addUserMessage(text) {
  const div = document.createElement('div');
  div.className = 'msg user';
  div.textContent = text;
  chat.appendChild(div);
  scrollToBottom();
}

// Turn "[n]" in the answer into hoverable citation tags.
function renderAnswerWithCitations(text, sources) {
  const safe = escapeHtml(text);
  return safe.replace(/\[(\d+)\]/g, (match, num) => {
    const idx = parseInt(num, 10) - 1;
    const src = sources && sources[idx];
    if (!src) return match;
    const score = (typeof src.score === 'number') ? ' | score ' + src.score.toFixed(3) : '';
    const tip = '<span class="cite-tip"><span class="tip-src">[' + num + '] ' +
      escapeHtml(src.source) + ' #' + escapeHtml(src.chunk_index) + score + '</span>' +
      escapeHtml(src.text) + '</span>';
    return '<span class="cite" tabindex="0">' + match + tip + '</span>';
  });
}

function addBotMessage(answer, sources) {
  const div = document.createElement('div');
  div.className = 'msg bot';
  const body = document.createElement('div');
  body.innerHTML = renderAnswerWithCitations(answer, sources);
  div.appendChild(body);

  if (sources && sources.length) {
    const list = document.createElement('div');
    list.className = 'sources';
    const title = document.createElement('div');
    title.className = 'sources-title';
    title.textContent = 'Sources';
    list.appendChild(title);
    sources.forEach((s, i) => {
      const item = document.createElement('div');
      item.className = 'source-item';
      const score = (typeof s.score === 'number') ? ' (score ' + s.score.toFixed(3) + ')' : '';
      item.innerHTML = '<span class="s-idx">[' + (i + 1) + ']</span>' +
        escapeHtml(s.source) + ' #' + escapeHtml(s.chunk_index) + score + ' - ' +
        escapeHtml(s.text.slice(0, 160)) + (s.text.length > 160 ? '...' : '');
      list.appendChild(item);
    });
    div.appendChild(list);
  }
  chat.appendChild(div);
  scrollToBottom();
}

function addErrorMessage(text) {
  const div = document.createElement('div');
  div.className = 'msg error';
  div.textContent = text;
  chat.appendChild(div);
  scrollToBottom();
}

async function loadDocs() {
  try {
    const res = await fetch('/api/docs');
    const data = await res.json();
    chunkBadge.textContent = data.total_chunks + (data.total_chunks === 1 ? ' chunk' : ' chunks');
    embedInfo.textContent = data.embedding_model + ' | top ' + data.top_k;
    headerInfo.textContent = data.documents.length + (data.documents.length === 1 ? ' file' : ' files') + ' indexed';

    fileList.innerHTML = '';
    if (!data.documents.length) {
      const li = document.createElement('li');
      li.innerHTML = '<span class="fname">No documents yet</span>';
      fileList.appendChild(li);
      return;
    }
    data.documents.forEach(doc => {
      const li = document.createElement('li');
      li.innerHTML = '<span class="fname" title="' + escapeHtml(doc.source) + '">' +
        escapeHtml(doc.source) + '</span><span class="fcount">' + doc.chunks + '</span>';
      fileList.appendChild(li);
    });
  } catch (err) {
    headerInfo.textContent = 'status unavailable';
  }
}

chatForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = questionInput.value.trim();
  if (!text) return;
  addUserMessage(text);
  questionInput.value = '';
  sendBtn.disabled = true;
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: text, history: chatHistory.slice(-6) })
    });
    const data = await res.json();
    const answer = data.answer || '(no answer)';
    addBotMessage(answer, data.sources || []);
    chatHistory.push({ role: 'user', content: text });
    chatHistory.push({ role: 'assistant', content: answer });
  } catch (err) {
    addErrorMessage('Request failed: ' + err);
  } finally {
    sendBtn.disabled = false;
    questionInput.focus();
  }
});

questionInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});

addDocBtn.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', async () => {
  const file = fileInput.files[0];
  if (!file) return;
  const formData = new FormData();
  formData.append('file', file);
  addDocBtn.disabled = true;
  addNote('Uploading ' + file.name + ' ...');
  try {
    const res = await fetch('/api/upload', { method: 'POST', body: formData });
    const data = await res.json();
    if (!res.ok) {
      addErrorMessage(data.error || 'Upload failed');
    } else {
      addNote('Added ' + data.source + ' (' + data.chunks + ' chunks)');
      await loadDocs();
    }
  } catch (err) {
    addErrorMessage('Upload failed: ' + err);
  } finally {
    fileInput.value = '';
    addDocBtn.disabled = false;
  }
});

reindexBtn.addEventListener('click', async () => {
  reindexBtn.disabled = true;
  addNote('Reindexing data/ ...');
  try {
    const res = await fetch('/api/reindex', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) {
      addErrorMessage(data.error || 'Reindex failed');
    } else {
      addNote('Reindexed ' + data.files + ' file(s), ' + data.chunks + ' chunk(s)');
      await loadDocs();
    }
  } catch (err) {
    addErrorMessage('Reindex failed: ' + err);
  } finally {
    reindexBtn.disabled = false;
  }
});

addNote('Ask a question about the indexed documents. Answers cite sources as [1], [2], ...');
loadDocs();
questionInput.focus();
