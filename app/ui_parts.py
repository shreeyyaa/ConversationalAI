"""Static HTML pieces (sidebar, header, status pill) for the Gradio chat UI. No model logic here."""

ROBOT_SVG = """
<svg viewBox="0 0 170 170" width="150" height="150" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <linearGradient id="helm" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#d9d6ff"/></linearGradient>
    <linearGradient id="scr" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0a1458"/><stop offset="1" stop-color="#17268f"/></linearGradient>
  </defs>
  <g stroke="#7f8cff" stroke-width="2" stroke-linecap="round"><path d="M16 30v8M12 34h8"/><path d="M152 62v8M148 66h8"/><path d="M30 120v6M27 123h6"/></g>
  <line x1="85" y1="14" x2="85" y2="34" stroke="#d8dcff" stroke-width="4" stroke-linecap="round"/>
  <circle cx="85" cy="12" r="8" fill="#5ea8ff"/>
  <rect x="10" y="68" width="20" height="40" rx="10" fill="#6f9bff"/><rect x="140" y="68" width="20" height="40" rx="10" fill="#6f9bff"/>
  <rect x="24" y="32" width="122" height="106" rx="46" fill="url(#helm)"/>
  <rect x="40" y="50" width="90" height="70" rx="33" fill="url(#scr)"/>
  <g stroke="#5fd7ff" stroke-width="5.5" fill="none" stroke-linecap="round">
    <path d="M60 82q10-15 21 0"/><path d="M89 82q10-15 21 0"/><path d="M73 98q12 12 24 0"/>
  </g>
</svg>
"""

FLAG_UK = """<svg class="flag" viewBox="0 0 30 20" width="22" height="15" aria-hidden="true"><rect width="30" height="20" rx="2" fill="#012169"/><path d="M0 0l30 20M30 0L0 20" stroke="#fff" stroke-width="4"/><path d="M0 0l30 20M30 0L0 20" stroke="#c8102e" stroke-width="1.6"/><path d="M15 0v20M0 10h30" stroke="#fff" stroke-width="6"/><path d="M15 0v20M0 10h30" stroke="#c8102e" stroke-width="3.4"/></svg>"""
FLAG_IN = """<svg class="flag" viewBox="0 0 30 20" width="22" height="15" aria-hidden="true"><rect width="30" height="20" rx="2" fill="#fff"/><path d="M0 2a2 2 0 0 1 2-2h26a2 2 0 0 1 2 2v5H0z" fill="#ff9933"/><path d="M0 13h30v5a2 2 0 0 1-2 2H2a2 2 0 0 1-2-2z" fill="#138808"/><circle cx="15" cy="10" r="2.6" fill="none" stroke="#000080" stroke-width="1"/></svg>"""

CHECK = """<span class="tick"><svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="#fff" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="5 12.5 10 17.5 19 7"/></svg></span>"""

WAVE = """
<svg class="sb-wave" viewBox="0 0 360 120" preserveAspectRatio="none" aria-hidden="true">
  <defs><linearGradient id="w1" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#7a4fe0" stop-opacity=".85"/><stop offset="1" stop-color="#4a7bff" stop-opacity=".55"/></linearGradient></defs>
  <path d="M0 55C60 20 110 20 170 50S290 95 360 45V120H0z" fill="url(#w1)"/>
  <path d="M0 80C70 55 120 60 190 85S300 105 360 78V120H0z" fill="#9a5be0" fill-opacity=".55"/>
</svg>
"""

SIDEBAR_HTML = f"""
<div class="sb">
  <div class="sb-hero">{ROBOT_SVG}</div>
  <h2 class="sb-title">Conversational AI</h2>
  <p class="sb-sub">Chat in English, Hindi &amp; Marathi</p>
  <div class="sb-rule"></div>
  <div class="sb-pill"><span class="bolt">&#9889;</span> Qwen3-4B + QLoRA</div>
  <div class="sb-features">
    <h3>Features</h3>
    <ul>
      <li>{CHECK}<span>Multilingual Chat</span></li>
      <li>{CHECK}<span>Smart Responses</span></li>
      <li>{CHECK}<span>Powered by Qwen3</span></li>
    </ul>
  </div>
  <div class="sb-rule"></div>
  <h3 class="sb-langs-title"><span>&#127760;</span> Languages</h3>
  <div class="sb-chips">
    <span class="chip chip-on">{FLAG_UK}English</span>
    <span class="chip">{FLAG_IN}&#2361;&#2367;&#2306;&#2342;&#2368;</span>
    <span class="chip">{FLAG_IN}&#2350;&#2352;&#2366;&#2336;&#2368;</span>
  </div>
  <div class="sb-bottom">
    {WAVE}
    <div class="sb-foot"><span class="heart">&#9829;</span> A Small Demo Project</div>
  </div>
</div>
"""

HEADER_HTML = """
<div class="hd">
  <span class="hd-wave">&#128075;</span>
  <div>
    <h1>Hello! How can I help you today?</h1>
    <p>Ask me anything &mdash; in English, Hindi or Marathi.</p>
  </div>
</div>
"""

STATUS_READY = '<div class="status status-ready"><span class="dot-on"></span>Model Ready</div>'
STATUS_PREVIEW = '<div class="status status-preview"><span class="dot-on"></span>Preview (no model)</div>'
STATUS_BUSY ='<div class="status status-busy"><span class="dot-on"></span>Generating&hellip;</div>'
