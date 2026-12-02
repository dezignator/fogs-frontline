"""
FOGS-FRONTLINE — static HTML results dashboard.

Combines metrics, per-round history and the manuscript figures into a single
self-contained HTML page that can be committed to ``results/`` or served from
GitHub Pages. No JavaScript frameworks, no external CDN — everything inline.

Public API
----------
``DashboardBuilder(config)``
``add_round_metrics(history)``
``add_table(name, df)``
``add_figure(name, path)``
``build(output_path)`` → Path
"""

from __future__ import annotations

import base64
import html
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

LOGGER = logging.getLogger("fogs.visualization.dashboard")


def _b64(path: Path) -> str:
    data = path.read_bytes()
    return base64.b64encode(data).decode("ascii")


@dataclass
class DashboardBuilder:
    config: Mapping[str, Any]
    title: str = "FOGS-FRONTLINE — Results Dashboard"
    subtitle: str = (
        "Federated machine learning IDS for industrial networks "
        "(Ali, 2025, doi:10.1093/cybsec/tyaf041)"
    )
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Path] = field(default_factory=dict)
    round_history: list[dict[str, Any]] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def add_round_metrics(self, history: list[dict[str, Any]]) -> None:
        self.round_history = list(history)
        LOGGER.info("Dashboard: added %d rounds of metrics", len(history))

    def add_table(self, name: str, df: pd.DataFrame) -> None:
        self.tables[name] = df
        LOGGER.info("Dashboard: table %r (%d rows)", name, len(df))

    def add_figure(self, name: str, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            LOGGER.warning("Dashboard: missing figure %s", p)
            return
        self.figures[name] = p

    def add_note(self, key: str, text: str) -> None:
        self.notes[key] = text

    # ------------------------------------------------------------------
    def build(self, output_path: str | Path = "results/dashboard.html") -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        parts = [
            "<!doctype html><html><head><meta charset='utf-8'>",
            f"<title>{html.escape(self.title)}</title>",
            self._style(),
            "</head><body>",
            "<header>",
            f"<h1>{html.escape(self.title)}</h1>",
            f"<p class='subtitle'>{html.escape(self.subtitle)}</p>",
            f"<p class='meta'>Generated {time.strftime('%Y-%m-%d %H:%M:%S')}</p>",
            "</header>",
        ]

        # headline metrics
        parts.append("<section><h2>Headline metrics</h2><div class='grid'>")
        for name, df in self.tables.items():
            if name == "ablation" and not df.empty:
                ours = df.iloc[-1]
                for label, key, fmt in (
                    ("Accuracy", "accuracy_mean", "{:.4f}"),
                    ("F1 (macro)", "f1_mean", "{:.4f}"),
                    ("Precision", "precision_mean", "{:.4f}"),
                    ("Recall", "recall_mean", "{:.4f}"),
                ):
                    parts.append(
                        f"<div class='card'><div class='kpi'>{label}</div>"
                        f"<div class='value'>{fmt.format(ours.get(key, 0))}</div></div>"
                    )
        parts.append("</div></section>")

        # round history
        if self.round_history:
            parts.append("<section><h2>Federated training history</h2>")
            parts.append(self._history_table(self.round_history))
            parts.append("</section>")

        # figures
        if self.figures:
            parts.append("<section><h2>Figures</h2><div class='figures'>")
            for name, path in self.figures.items():
                b64 = _b64(path)
                parts.append(
                    f"<figure><img src='data:image/png;base64,{b64}' alt='{html.escape(name)}'/>"
                    f"<figcaption>{html.escape(name)}</figcaption></figure>"
                )
            parts.append("</div></section>")

        # tables
        for name, df in self.tables.items():
            parts.append(f"<section><h2>{html.escape(name)}</h2>")
            parts.append(df.to_html(index=False, float_format=lambda v: f"{v:.4f}", classes="data"))
            parts.append("</section>")

        # notes
        if self.notes:
            parts.append("<section><h2>Notes</h2><ul>")
            for k, v in self.notes.items():
                parts.append(f"<li><b>{html.escape(k)}</b>: {html.escape(v)}</li>")
            parts.append("</ul></section>")

        parts.append("</body></html>")
        out.write_text("".join(parts), encoding="utf-8")
        LOGGER.info("Dashboard → %s (%.1f KB)", out, out.stat().st_size / 1024)
        return out

    # ------------------------------------------------------------------
    def _history_table(self, rows: list[dict[str, Any]]) -> str:
        if not rows:
            return "<p>(no history)</p>"
        keys = [k for k in rows[0].keys() if not isinstance(rows[0][k], (dict, list))]
        html_rows = ["<table class='data'><thead><tr>"]
        html_rows.extend(f"<th>{html.escape(k)}</th>" for k in keys)
        html_rows.append("</tr></thead><tbody>")
        for row in rows:
            html_rows.append("<tr>")
            for k in keys:
                v = row[k]
                if isinstance(v, float):
                    html_rows.append(f"<td>{v:.4f}</td>")
                else:
                    html_rows.append(f"<td>{html.escape(str(v))}</td>")
            html_rows.append("</tr>")
        html_rows.append("</tbody></table>")
        return "".join(html_rows)

    @staticmethod
    def _style() -> str:
        return (
            "<style>"
            "body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;"
            "max-width:1200px;margin:2em auto;padding:0 1em;color:#1a1a1a;}"
            "header{border-bottom:3px solid #1f77b4;padding-bottom:1em;margin-bottom:1em;}"
            "h1{margin-bottom:.1em;}"
            ".subtitle{color:#555;margin:.2em 0;}"
            ".meta{color:#888;font-size:.85em;}"
            "h2{margin-top:2em;border-left:5px solid #2a9d8f;padding-left:.6em;}"
            ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1em;}"
            ".card{background:#f4f8fb;border:1px solid #d8e4ec;border-radius:8px;padding:1em;}"
            ".kpi{font-size:.85em;color:#555;}"
            ".value{font-size:1.8em;font-weight:700;color:#1f77b4;margin-top:.2em;}"
            ".figures{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:1em;}"
            "figure{margin:0;background:#fafbfc;border:1px solid #e2e8ef;border-radius:8px;overflow:hidden;}"
            "figure img{width:100%;display:block;}"
            "figcaption{padding:.5em .8em;font-size:.85em;color:#555;}"
            "table.data{width:100%;border-collapse:collapse;margin:1em 0;font-size:.88em;}"
            "table.data th{background:#1f77b4;color:white;padding:.45em .6em;text-align:left;}"
            "table.data td{padding:.35em .6em;border-bottom:1px solid #eef2f6;}"
            "table.data tr:nth-child(even){background:#f7fafc;}"
            "</style>"
        )
