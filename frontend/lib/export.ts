export function downloadBlob(blob: Blob, filename: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = filename; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

/** CSV with UTF-8 BOM (Excel-friendly for Hebrew). null -> empty cell (never 0). */
export function downloadCsv(filename: string, rows: Record<string, string | number | boolean | null | undefined>[]) {
  if (!rows.length) return;
  const cols = Object.keys(rows[0]);
  const esc = (v: unknown) => (v === null || v === undefined ? "" : `"${String(v).replace(/"/g, '""')}"`);
  const csv = [cols.map(esc).join(","), ...rows.map((r) => cols.map((c) => esc(r[c])).join(","))].join("\r\n");
  downloadBlob(new Blob(["﻿" + csv], { type: "text/csv;charset=utf-8" }), filename);
}

const raf = () => new Promise<void>((r) => requestAnimationFrame(() => r()));
let fontCss: Promise<string> | null = null;

/** Embeds the app's web fonts (Heebo) as data URLs so the exported image keeps Hebrew and Latin glyphs. */
function embeddedFonts(): Promise<string> {
  fontCss ??= (async () => {
    const out: string[] = [];
    for (const sheet of Array.from(document.styleSheets)) {
      let rules: CSSRuleList; try { rules = sheet.cssRules; } catch { continue; }
      for (const r of Array.from(rules)) {
        if (!(r instanceof CSSFontFaceRule) || !/heebo/i.test(r.style.getPropertyValue("font-family"))) continue;
        const m = /url\(["']?([^"')]+)["']?\)/.exec(r.style.getPropertyValue("src")); if (!m) continue;
        try {
          const buf = await (await fetch(new URL(m[1], sheet.href ?? location.href).href)).arrayBuffer();
          let bin = ""; const u8 = new Uint8Array(buf); for (let k = 0; k < u8.length; k += 0x8000) bin += String.fromCharCode(...u8.subarray(k, k + 0x8000));
          out.push(`@font-face{font-family:'Heebo Variable';font-weight:100 900;font-style:normal;src:url(data:font/woff2;base64,${btoa(bin)}) format('woff2');unicode-range:${r.style.getPropertyValue("unicode-range")};}`);
        } catch { /* a missing subset only falls back to the next font */ }
      }
    }
    return out.join("\n");
  })();
  return fontCss;
}

/** Copies the computed style of every node onto its clone, so the clone renders identically outside the page's CSS. */
function inlineStyles(src: Element, dst: Element) {
  const cs = getComputedStyle(src); const d = dst as HTMLElement;
  for (const prop of Array.from(cs)) d.style.setProperty(prop, cs.getPropertyValue(prop), cs.getPropertyPriority(prop));
  const sk = Array.from(src.children), dk = Array.from(dst.children);
  sk.forEach((c, i) => { if (c.hasAttribute("data-export-ignore")) dk[i].remove(); });
  const keepS = sk.filter((c) => !c.hasAttribute("data-export-ignore")), keepD = Array.from(dst.children);
  keepS.forEach((c, i) => inlineStyles(c, keepD[i]));
}

/**
 * Exports a whole element (title, axes, legend, notes, labels) as a high-resolution PNG on a clean white background,
 * whatever the page theme. Elements marked data-export-ignore (download buttons) are left out.
 * Shared by every chart / matrix on every screen.
 */
export async function exportElementPng(el: HTMLElement | null, filename: string, scale = 3): Promise<void> {
  if (!el) return;
  const root = document.documentElement, wasDark = root.classList.contains("dark");
  try {
    await document.fonts.ready; await embeddedFonts();
    if (wasDark) root.classList.remove("dark"); // the export is always light, even in dark mode
    await raf(); await raf(); await new Promise((r) => setTimeout(r, 150)); // let fonts/layout/animations settle
    const rect = el.getBoundingClientRect(), pad = 24;
    const w = Math.ceil(rect.width), h = Math.ceil(rect.height);
    const clone = el.cloneNode(true) as HTMLElement;
    inlineStyles(el, clone);
    clone.style.setProperty("margin", "0"); clone.style.setProperty("box-shadow", "none"); clone.style.setProperty("width", `${w}px`); clone.style.setProperty("height", "auto");
    const W = w + pad * 2, H = h + pad * 2;
    const wrap = document.createElementNS("http://www.w3.org/1999/xhtml", "div") as HTMLDivElement;
    wrap.setAttribute("style", `box-sizing:border-box;width:${W}px;padding:${pad}px;background:#ffffff;direction:rtl;font-family:'Heebo Variable',Arial,sans-serif;color:#0f172a;`);
    wrap.appendChild(clone);
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}"><style>${await embeddedFonts()}</style><foreignObject x="0" y="0" width="${W}" height="${H}">${new XMLSerializer().serializeToString(wrap)}</foreignObject></svg>`;
    const img = new Image(); img.decoding = "sync";
    await new Promise<void>((ok, bad) => { img.onload = () => ok(); img.onerror = () => bad(new Error("render failed")); img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg); });
    const k = Math.min(scale, 8000 / Math.max(W, H)), c = document.createElement("canvas");
    c.width = Math.round(W * k); c.height = Math.round(H * k);
    const ctx = c.getContext("2d")!; ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, c.width, c.height); ctx.scale(k, k); ctx.drawImage(img, 0, 0, W, H);
    const blob = await new Promise<Blob | null>((r) => c.toBlob(r, "image/png"));
    if (blob) downloadBlob(blob, filename);
  } finally {
    if (wasDark) root.classList.add("dark");
  }
}

/** File name: fairmed-<chart>-<dataset split>.png (the split is already part of `base` where relevant). */
export const pngName = (base: string) => `fairmed-${base.replace(/^fairmed-/, "")}.png`;
