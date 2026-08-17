const form = document.querySelector('#ask-form');
const conversation = document.querySelector('#conversation');
const dialog = document.querySelector('#source-dialog');
const escapeHtml = value => value.replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

function renderClaims(data) {
  if (data.refused) return `<p>${escapeHtml(data.text || 'Insufficient grounding in the available 3GPP specifications to answer this question.')}</p>`;
  const sources = data.sources || [];
  const byId = new Map(sources.map(source => [source.id, source]));
  if (!data.claims?.length) return `<p>${escapeHtml(data.text || '')}</p>`;
  return data.claims.map(claim => {
    const buttons = (claim.citations || []).map((citation, index) => {
      const candidates = (claim.source_ids || []).map(id => byId.get(id)).filter(Boolean);
      const source = candidates.find(item => item.citation === citation) || candidates[index] || sources.find(item => item.citation === citation);
      return source
        ? `<button class="citation" data-id="${escapeHtml(source.id)}">${escapeHtml(citation)}</button>`
        : `<span class="citation-unavailable">${escapeHtml(citation)}</span>`;
    }).join(' ');
    return `<p>${escapeHtml(claim.text)}${buttons ? ` ${buttons}` : ''}</p>`;
  }).join('');
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  const query = document.querySelector('#query').value.trim();
  if (!query) return;
  conversation.querySelector('.welcome')?.remove();
  conversation.insertAdjacentHTML('beforeend', `<article class="question"><span class="label">QUESTION</span><p>${escapeHtml(query)}</p></article>`);
  const button = form.querySelector('button'); button.disabled = true; button.textContent = 'Verifying evidence…';
  try {
    const token = document.querySelector('#access-token').value;
    const headers = {'Content-Type':'application/json'}; if (token) headers.Authorization=`Bearer ${token}`;
    const response = await fetch('/api/chat', {method:'POST', headers, body:JSON.stringify({query, release:document.querySelector('#release').value, spec_number:document.querySelector('#spec').value})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Request failed');
    const sources = data.sources || [];
    const sourceCount = Number.isInteger(data.source_count) ? data.source_count : new Set(sources.map(source => source.citation)).size;
    const passageCount = Number.isInteger(data.evidence_passage_count) ? data.evidence_passage_count : sources.length;
    const evidenceLabel = data.refused ? '' : sourceCount === passageCount
      ? `${sourceCount} source${sourceCount===1?'':'s'}`
      : `${sourceCount} source${sourceCount===1?'':'s'}, ${passageCount} evidence passages`;
    const badges = [data.assumed_release ? `Assumed Rel-${data.assumed_release}` : '', data.release_conflict ? 'Release conflict surfaced' : '', evidenceLabel].filter(Boolean);
    conversation.insertAdjacentHTML('beforeend', `<article class="answer ${data.refused?'refusal':''}"><span class="label">${data.refused?'INSUFFICIENT GROUNDING':'VERIFIED ANSWER'}</span>${renderClaims(data)}<div class="meta">${badges.map(x=>`<span class="pill">${escapeHtml(x)}</span>`).join('')}</div></article>`);
  } catch (error) {
    conversation.insertAdjacentHTML('beforeend', `<article class="answer refusal"><span class="label">ERROR</span><p>${escapeHtml(error.message)}</p></article>`);
  } finally { button.disabled=false; button.innerHTML='Retrieve answer <span>→</span>'; document.querySelector('#query').value=''; window.scrollTo({top:document.body.scrollHeight,behavior:'smooth'}); }
});

conversation.addEventListener('click', async event => {
  const target = event.target.closest('.citation'); if (!target) return;
  const token = document.querySelector('#access-token').value; const headers = token ? {Authorization:`Bearer ${token}`} : {};
  try {
    const response = await fetch(`/api/source/${encodeURIComponent(target.dataset.id)}`, {headers});
    const source = await response.json();
    if (!response.ok) throw new Error(source.error || 'Source could not be loaded');
  document.querySelector('#source-citation').textContent=source.citation;
  document.querySelector('#source-title').textContent=`${source.section_title} — ${source.spec_title}`;
    document.querySelector('#source-text').textContent=source.text; dialog.showModal();
  } catch (error) {
    conversation.insertAdjacentHTML('beforeend', `<article class="answer refusal"><span class="label">SOURCE ERROR</span><p>${escapeHtml(error.message)}</p></article>`);
  }
});
dialog.querySelector('.close').addEventListener('click',()=>dialog.close());

fetch('/api/health').then(response => {
  if (!response.ok) throw new Error('Health check failed');
  return response.json();
}).then(health => {
  const status = document.querySelector('#runtime-status');
  const labels = {
    offline: 'Local baseline mode',
    'local-models': 'Local model-backed mode',
    production: 'Production verified mode',
  };
  status.textContent = labels[health.mode] || 'Verified mode';
  status.title = `Specs: ${health.specifications.join(', ')}; releases: ${health.releases.join(', ')}`;
  const scope = Object.entries(health.coverage || {}).map(([spec, releases]) => `TS ${spec} (Rel-${releases.join('/')})`).join(', ');
  document.querySelector('#corpus-scope').textContent = `Available corpus: ${scope}. Every returned factual sentence is checked against its cited source.`;
}).catch(() => {
  document.querySelector('#runtime-status').textContent = 'Service unavailable';
});
