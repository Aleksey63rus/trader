"""График сравнения target-first по экспериментам этапа E."""
from __future__ import annotations

import json
from pathlib import Path

import plotly.graph_objects as go

OUT = Path(__file__).resolve().parent / "stage_e"


def main() -> None:
    fig = go.Figure()
    for symbol in ("SBER", "IMOEX"):
        summary = json.loads((OUT / f"{symbol}_summary.json").read_text(encoding="utf-8"))
        xs, ys, text = [], [], []
        for name in ("E1", "E2", "E3", "E4", "E5", "E6"):
            row = summary["summary"][name]["target_first"]
            xs.append(name)
            ys.append(0 if row["rate"] is None else row["rate"])
            text.append(f"{row['count']}/{row['denominator']}")
        fig.add_bar(name=symbol, x=xs, y=ys, text=text, textposition="outside")
    fig.update_layout(
        title="Доля target_first среди разрешённых эпизодов",
        yaxis_title="target-first rate",
        barmode="group",
        template="plotly_white",
        yaxis_range=[0, 0.55],
    )
    fig.write_html(OUT / "target_first_by_experiment.html")
    reports = [
        json.loads((OUT / f"{symbol}_summary.json").read_text(encoding="utf-8"))
        for symbol in ("SBER", "IMOEX")
    ]
    (OUT / "run.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
