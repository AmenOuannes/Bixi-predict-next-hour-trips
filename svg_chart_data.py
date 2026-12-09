#!/usr/bin/env python3
"""Read the data back from a matplotlib SVG chart.

matplotlib writes exact coordinates and keeps every text as an XML comment, so the values
of a bar or line chart can be recovered when the runs that made it are not available.
Only linear axes are supported; each value is mapped from the axis ticks.
"""

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

SVG = "{http://www.w3.org/2000/svg}"
XLINK = "{http://www.w3.org/1999/xlink}"
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")
_MINUS = "−"


@dataclass
class Axes:
    """One subplot: its texts, ticks, bars and lines in data units."""

    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    xticks: list[tuple[float, str]] = field(default_factory=list)  # (pixel x, label)
    yticks: list[tuple[float, str]] = field(default_factory=list)  # (pixel y, label)
    bars: list[dict] = field(default_factory=list)  # {"x": center px, "height": value, "color": fill}
    lines: list[dict] = field(default_factory=list)  # {"points": [(px x, value)], "color", "dash"}
    hlines: list[dict] = field(default_factory=list)  # {"value", "color", "dash"}
    legend: list[str] = field(default_factory=list)

    def y_value(self, pixel: float) -> float:
        points = [(position, float(label.replace(_MINUS, "-"))) for position, label in self.yticks
                  if _is_number(label)]
        (p0, v0), (p1, v1) = points[0], points[-1]
        return v0 + (pixel - p0) * (v1 - v0) / (p1 - p0)


def _is_number(text: str) -> bool:
    return bool(re.fullmatch(r"-?\d+(?:\.\d+)?", text.replace(_MINUS, "-").strip()))


def _comment(group) -> str:
    """Text of a group: matplotlib stores it as a comment (text drawn as paths) or a <text> element."""
    for node in group.iter():
        if callable(node.tag) and node.text:  # xml comment
            return node.text.strip()
    for node in group.iter(f"{SVG}text"):
        text = "".join(node.itertext()).strip()
        if text:
            return text
    return ""


def _path_points(d: str) -> list[tuple[float, float]]:
    values = [float(v) for v in _NUMBER.findall(d)]
    return list(zip(values[::2], values[1::2]))


def _style(node, name: str) -> str | None:
    match = re.search(rf"{name}:\s*([^;]+)", node.get("style", ""))
    return match.group(1).strip() if match else None


def read_chart(path: str | Path) -> list[Axes]:
    """Return the axes of a matplotlib SVG chart, with bars and lines converted to data units."""
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.parse(path, parser).getroot()
    result = []
    for group in root.iter(f"{SVG}g"):
        if not re.fullmatch(r"axes_\d+", group.get("id", "")):
            continue
        axes = Axes()
        children = list(group)
        for child in children:
            name = child.get("id", "")
            if name.startswith(("xtick_", "ytick_")):
                use = next(child.iter(f"{SVG}use"), None)
                label = _comment(child)
                if use is None:
                    continue
                if name.startswith("xtick_"):
                    axes.xticks.append((float(use.get("x")), label))
                else:
                    axes.yticks.append((float(use.get("y")), label))
            elif name.startswith(("matplotlib.axis_", "xaxis", "yaxis")):
                for tick in child:
                    tick_id = tick.get("id", "")
                    use = next(tick.iter(f"{SVG}use"), None)
                    if tick_id.startswith("xtick_") and use is not None:
                        axes.xticks.append((float(use.get("x")), _comment(tick)))
                    elif tick_id.startswith("ytick_") and use is not None:
                        axes.yticks.append((float(use.get("y")), _comment(tick)))
                texts = [_comment(t) for t in child if t.get("id", "").startswith("text_")]
                texts = [t for t in texts if t]
                if texts:
                    label = texts[-1]
                    if name.startswith("matplotlib.axis_1"):
                        axes.xlabel = label
                    else:
                        axes.ylabel = label
        # Bars: closed rectangles among patches; lines: line2d groups outside the ticks.
        raw_bars, raw_lines = [], []
        for child in children:
            name = child.get("id", "")
            if name.startswith("patch_"):
                node = next(child.iter(f"{SVG}path"), None)
                if node is None:
                    continue
                points = _path_points(node.get("d"))
                xs, ys = {round(x, 3) for x, _ in points}, {round(y, 3) for _, y in points}
                if len(xs) == 2 and len(ys) == 2 and "z" in node.get("d").lower():
                    raw_bars.append((points, _style(node, "fill")))
            elif name.startswith("line2d_"):
                node = next(child.iter(f"{SVG}path"), None)
                if node is not None:
                    raw_lines.append((_path_points(node.get("d")), _style(node, "stroke"),
                                      _style(node, "stroke-dasharray")))
            elif name.startswith("text_"):
                text = _comment(child)
                if text and not axes.title:
                    axes.title = text
            elif name.startswith("legend_"):
                axes.legend = [t for t in (_comment(g) for g in child if g.get("id", "").startswith("text_")) if t]
        if not axes.yticks:
            continue
        # The first bar-shaped patch is the axes background (the full frame).
        frame = max(raw_bars, key=lambda bar: _area(bar[0]), default=None)
        for points, color in raw_bars:
            if frame is not None and points is frame[0]:
                continue
            ys = sorted({y for _, y in points})
            xs = sorted({x for x, _ in points})
            base, top = ys[-1], ys[0]
            axes.bars.append({"x": (xs[0] + xs[-1]) / 2, "height": axes.y_value(top) - axes.y_value(base),
                              "top": axes.y_value(top), "color": color})
        for points, color, dash in raw_lines:
            values = [(x, axes.y_value(y)) for x, y in points]
            if len(points) == 2 and abs(points[0][1] - points[1][1]) < 1e-6:
                axes.hlines.append({"value": values[0][1], "color": color, "dash": dash,
                                    "x0": points[0][0], "x1": points[1][0]})
            else:
                axes.lines.append({"points": values, "color": color, "dash": dash})
        result.append(axes)
    return result


def _area(points) -> float:
    xs, ys = [x for x, _ in points], [y for _, y in points]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))
