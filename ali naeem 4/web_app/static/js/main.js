/**
 * main.js — RansomShield Frontend Logic
 * =======================================
 * Shared utilities used across all pages.
 * Page-specific logic lives in each template's <script> block.
 */

'use strict';

// ============================================================
// Global Plotly chart defaults (dark theme)
// ============================================================
const CHART_LAYOUT = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor:  'rgba(0,0,0,0)',
    font:   { color: '#e0e0e0', size: 11 },
    margin: { t: 40, b: 50, l: 60, r: 20 },
    xaxis:  { color: '#a0a0c0', gridcolor: '#1a1a3e', zerolinecolor: '#2a2a5a' },
    yaxis:  { color: '#a0a0c0', gridcolor: '#1a1a3e', zerolinecolor: '#2a2a5a' },
    legend: { bgcolor: 'rgba(0,0,0,0)', bordercolor: '#2a2a5a', font: { color: '#a0a0c0' } }
};

const CHART_CONFIG = {
    responsive: true,
    displayModeBar: true,
    modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
    displaylogo: false
};

// Brand color palette
const COLORS = {
    normal:  '#4aff9a',
    anomaly: '#ff4a6a',
    blue:    '#4a9eff',
    purple:  '#9a4aff',
    orange:  '#ffa04a',
    cyan:    '#4afff0'
};

// ============================================================
// Utility Functions
// ============================================================

/**
 * Format a number with thousands separators.
 * @param {number} n
 * @returns {string}
 */
function formatNumber(n) {
    if (n === null || n === undefined) return '-';
    return Number(n).toLocaleString();
}

/**
 * Format a float as a percentage string.
 * @param {number} v  — value between 0 and 1
 * @param {number} dp — decimal places
 */
function formatPct(v, dp = 2) {
    return (v * 100).toFixed(dp) + '%';
}

/**
 * Format a float to a fixed number of decimal places.
 * @param {number} v
 * @param {number} dp
 */
function formatFloat(v, dp = 4) {
    if (v === null || v === undefined) return '-';
    return Number(v).toFixed(dp);
}

/**
 * Return a CSS color string based on metric quality (0-1 scale).
 * green >= 0.9, orange >= 0.7, red < 0.7
 */
function metricColor(v) {
    if (v >= 0.9) return 'var(--accent-green)';
    if (v >= 0.7) return 'var(--accent-orange)';
    return 'var(--accent-red)';
}

/**
 * Show a toast/alert message to the user.
 * @param {string} msg   — message text
 * @param {string} type  — 'success' | 'error' | 'info'
 * @param {number} duration — ms before auto-hide (0 = no auto-hide)
 */
function showToast(msg, type = 'info', duration = 4000) {
    // Create or reuse toast container
    let container = document.getElementById('toast-container');
    if (!container) {
        container = document.createElement('div');
        container.id = 'toast-container';
        container.style.cssText = `
            position: fixed; bottom: 24px; right: 24px;
            display: flex; flex-direction: column; gap: 10px; z-index: 9999;
        `;
        document.body.appendChild(container);
    }

    const colors = {
        success: { bg: 'rgba(74,255,154,0.15)', border: 'rgba(74,255,154,0.4)', text: '#4aff9a' },
        error:   { bg: 'rgba(255,74,106,0.15)', border: 'rgba(255,74,106,0.4)', text: '#ff4a6a' },
        info:    { bg: 'rgba(74,158,255,0.15)', border: 'rgba(74,158,255,0.4)', text: '#4a9eff' }
    };
    const c = colors[type] || colors.info;

    const toast = document.createElement('div');
    toast.style.cssText = `
        background: ${c.bg}; border: 1px solid ${c.border}; color: ${c.text};
        padding: 12px 20px; border-radius: 6px; font-size: 0.88rem;
        max-width: 380px; box-shadow: 0 4px 16px rgba(0,0,0,0.4);
        animation: slideIn 0.3s ease;
    `;
    toast.textContent = msg;
    container.appendChild(toast);

    if (duration > 0) {
        setTimeout(() => toast.remove(), duration);
    }
}

// ============================================================
// Shared DOM Helpers
// ============================================================

/**
 * Show or hide an element by ID.
 * @param {string} id
 * @param {boolean} visible
 */
function setVisible(id, visible) {
    const el = document.getElementById(id);
    if (el) el.style.display = visible ? 'block' : 'none';
}

/**
 * Set the text content of an element by ID.
 * @param {string} id
 * @param {string} text
 */
function setText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
}

/**
 * Set the inner HTML of an element by ID.
 * @param {string} id
 * @param {string} html
 */
function setHTML(id, html) {
    const el = document.getElementById(id);
    if (el) el.innerHTML = html;
}

// ============================================================
// API Helper
// ============================================================

/**
 * Make a JSON POST request.
 * @param {string} url
 * @param {object} body
 * @returns {Promise<object>}
 */
async function postJSON(url, body) {
    const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ error: res.statusText }));
        throw new Error(err.error || `HTTP ${res.status}`);
    }
    return res.json();
}

/**
 * Make a GET request returning JSON.
 * @param {string} url
 * @returns {Promise<object>}
 */
async function getJSON(url) {
    const res = await fetch(url);
    if (!res.ok) {
        const err = await res.json().catch(() => ({ error: res.statusText }));
        throw new Error(err.error || `HTTP ${res.status}`);
    }
    return res.json();
}

// ============================================================
// Plotly Helper Functions
// ============================================================

/**
 * Create a base layout object merged with custom overrides.
 * @param {object} overrides
 * @returns {object}
 */
function makeLayout(overrides = {}) {
    return Object.assign({}, CHART_LAYOUT, overrides, {
        xaxis: Object.assign({}, CHART_LAYOUT.xaxis, overrides.xaxis || {}),
        yaxis: Object.assign({}, CHART_LAYOUT.yaxis, overrides.yaxis || {})
    });
}

/**
 * Plot a bar chart in a div.
 * @param {string} divId
 * @param {string[]} x
 * @param {number[]} y
 * @param {object} opts — optional { colors, title, xLabel, yLabel, height }
 */
function plotBar(divId, x, y, opts = {}) {
    Plotly.newPlot(divId, [{
        x, y,
        type: 'bar',
        marker: { color: opts.colors || COLORS.blue },
        text: y.map(v => formatNumber(v)),
        textposition: 'outside',
        textfont: { color: '#e0e0e0', size: 10 }
    }], makeLayout({
        title: opts.title ? { text: opts.title, font: { color: COLORS.cyan, size: 13 } } : undefined,
        height: opts.height || 300,
        xaxis: { title: opts.xLabel || '' },
        yaxis: { title: opts.yLabel || '' }
    }), CHART_CONFIG);
}

/**
 * Plot a line chart in a div.
 * @param {string} divId
 * @param {Array<{x, y, name, color}>} traces
 * @param {object} opts
 */
function plotLine(divId, traces, opts = {}) {
    const data = traces.map(t => ({
        x: t.x, y: t.y,
        type: 'scatter', mode: 'lines',
        name: t.name,
        line: { color: t.color || COLORS.blue, width: 2 }
    }));

    Plotly.newPlot(divId, data, makeLayout({
        title: opts.title ? { text: opts.title, font: { color: COLORS.cyan, size: 13 } } : undefined,
        height: opts.height || 300,
        xaxis: { title: opts.xLabel || '' },
        yaxis: { title: opts.yLabel || '' }
    }), CHART_CONFIG);
}

// ============================================================
// Keyboard Shortcuts
// ============================================================
document.addEventListener('keydown', function (e) {
    // ESC closes any open modal
    if (e.key === 'Escape') {
        document.querySelectorAll('.modal.active').forEach(m => m.classList.remove('active'));
    }
});

// ============================================================
// Highlight active nav link based on current path
// ============================================================
(function highlightNav() {
    const path = window.location.pathname;
    document.querySelectorAll('.nav-links a').forEach(link => {
        const href = link.getAttribute('href');
        if (href === path || (href !== '/' && path.startsWith(href))) {
            link.classList.add('active');
        }
    });
})();

// ============================================================
// Add slide-in animation CSS
// ============================================================
(function injectAnimations() {
    const style = document.createElement('style');
    style.textContent = `
        @keyframes slideIn {
            from { opacity: 0; transform: translateX(20px); }
            to   { opacity: 1; transform: translateX(0); }
        }
        @keyframes fadeIn {
            from { opacity: 0; }
            to   { opacity: 1; }
        }
    `;
    document.head.appendChild(style);
})();

console.log('[RansomShield] main.js loaded.');
