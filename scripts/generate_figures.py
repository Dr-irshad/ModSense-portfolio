"""Write the vector figures used by paper/main_tai.tex.

Outputs, under paper/figures/:
  architecture.pdf  three-panel ingress, slots, and verification diagram
  fall_fsm.pdf      descent memory, fall, prolonged lying, and clear
  teaser.pdf        same drawing as architecture.pdf for a full-width figure

No third-party package is required.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _pdf(path: Path, width: int, height: int, stream: str) -> None:
    data = stream.encode("latin-1")
    parts: list[bytes] = [b"%PDF-1.4\n"]
    offsets: list[int] = []

    def obj(index: int, body: bytes) -> None:
        offsets.append(sum(len(part) for part in parts))
        parts.append(f"{index} 0 obj\n".encode("ascii"))
        parts.append(body)
        if not body.endswith(b"\n"):
            parts.append(b"\n")
        parts.append(b"endobj\n")

    obj(1, b"<< /Type /Catalog /Pages 2 0 R >>")
    obj(2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    obj(
        3,
        (
            "<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 {width} {height}] "
            "/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        ).encode("ascii"),
    )
    obj(4, f"<< /Length {len(data)} >>\nstream\n".encode("ascii") + data + b"endstream")
    obj(5, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    xref_at = sum(len(part) for part in parts)
    xref = [f"xref\n0 {len(offsets) + 1}\n".encode("ascii"), b"0000000000 65535 f \n"]
    for offset in offsets:
        xref.append(f"{offset:010d} 00000 n \n".encode("ascii"))
    parts.extend(xref)
    parts.append(
        (
            f"trailer << /Size {len(offsets) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_at}\n%%EOF\n"
        ).encode("ascii")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(parts))


def _text(lines: list[tuple[int, int, str]]) -> str:
    commands = ["BT", "/F1 8 Tf", "0.12 0.16 0.22 rg"]
    for x, y, text in lines:
        commands.append(f"1 0 0 1 {x} {y} Tm ({_escape(text)}) Tj")
    commands.append("ET")
    return "\n".join(commands)


def architecture_stream() -> str:
    commands = [
        "0.96 0.97 0.98 rg",
        "0 0 540 188 re f",
        "0.8 w",
    ]
    panels = ((16, 28, 164, 132), (188, 28, 164, 132), (360, 28, 164, 132))
    for x, y, w, h in panels:
        commands.append("0.93 0.95 0.97 rg")
        commands.append(f"{x} {y} {w} {h} re f")
        commands.append("0.18 0.28 0.40 RG")
        commands.append(f"{x} {y} {w} {h} re S")
    commands.extend(
        [
            "0.20 0.32 0.45 RG",
            "1.4 w",
            "180 94 m 188 94 l S",
            "184 98 m 188 94 l 184 90 l S",
            "352 94 m 360 94 l S",
            "356 98 m 360 94 l 356 90 l S",
        ]
    )
    lines = [
        (24, 142, "1  Ingress"),
        (24, 124, "Up to 24 local lanes"),
        (24, 108, "Adaptive stride"),
        (24, 92, "N<=4 keeps stride 2"),
        (24, 76, "else min(2+floor(N/4), 8)"),
        (24, 56, "Mask head joints 0-4"),
        (24, 40, "Release the raster"),
        (196, 142, "2  Resident slots"),
        (196, 124, "Skeleton track V_t"),
        (196, 108, "y increases downward"),
        (196, 92, "Hips 11-12"),
        (196, 76, "Shoulders 5-6"),
        (196, 56, "No weights in this repo"),
        (196, 40, "Area gate, score >= 0.50"),
        (368, 142, "3  Verify"),
        (368, 124, "Streak reaches K=3"),
        (368, 108, "Descent memory 2.0 s"),
        (368, 92, "Then still floor pose"),
        (368, 76, "Prolonged at 60 s"),
        (368, 56, "SQLite stores the label"),
        (368, 40, "not the face pixels"),
    ]
    commands.append(_text(lines))
    return "\n".join(commands) + "\n"


def fsm_stream() -> str:
    commands = [
        "0.97 0.98 0.99 rg",
        "0 0 540 210 re f",
        "0.9 w",
    ]
    boxes = ((18, 78, 112, 52), (150, 78, 112, 52), (282, 78, 112, 52), (414, 78, 100, 52))
    for x, y, w, h in boxes:
        commands.append("0.93 0.95 0.97 rg")
        commands.append(f"{x} {y} {w} {h} re f")
        commands.append("0.18 0.28 0.40 RG")
        commands.append(f"{x} {y} {w} {h} re S")
    commands.extend(
        [
            "0.20 0.32 0.45 RG",
            "1.2 w",
            "130 104 m 150 104 l S",
            "146 108 m 150 104 l 146 100 l S",
            "262 104 m 282 104 l S",
            "278 108 m 282 104 l 278 100 l S",
            "394 104 m 414 104 l S",
            "410 108 m 414 104 l 410 100 l S",
        ]
    )
    lines = [
        (28, 148, "Stored label starts clear."),
        (28, 108, "Descent"),
        (28, 92, "memory bit, 2.0 s"),
        (160, 108, "Fall"),
        (160, 92, "state = fall"),
        (292, 108, "Prolonged lying"),
        (292, 92, "state = prolonged"),
        (424, 108, "Clear"),
        (424, 92, "state = clear"),
        (24, 58, "v_hip >= 0.90 and v_shoulder >= 0.45"),
        (156, 58, "still, on floor, memory on"),
        (292, 58, "still on floor for 60 s"),
        (420, 58, "hip or shoulders"),
        (420, 46, "leave the floor"),
        (24, 28, "Floor test: y_hip >= 0.72 and y_shoulder >= 0.60. y grows downward."),
        (24, 14, "Still: both absolute velocities <= 0.08."),
    ]
    commands.append(_text(lines))
    return "\n".join(commands) + "\n"


def main() -> None:
    _pdf(FIG / "architecture.pdf", 540, 188, architecture_stream())
    _pdf(FIG / "teaser.pdf", 540, 188, architecture_stream())
    _pdf(FIG / "fall_fsm.pdf", 540, 210, fsm_stream())
    print(FIG / "architecture.pdf")
    print(FIG / "fall_fsm.pdf")
    print(FIG / "teaser.pdf")


if __name__ == "__main__":
    main()
