"""Write paper/figures/teaser.pdf, a one-page vector diagram of the public pipeline.

The figure has three panels that match pipeline_core.py and fall_rule.py:
ingress with privacy masking, resident slots on skeletal tracks, and the
3-frame consensus plus the kinematic fall machine. No external package is
required.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures" / "teaser.pdf"

PAGE_W = 540
PAGE_H = 188


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _stream() -> str:
    commands: list[str] = [
        "0.96 0.97 0.98 rg",
        f"0 0 {PAGE_W} {PAGE_H} re f",
        "0.15 0.22 0.32 RG",
        "0.8 w",
    ]
    panels = (
        (16, 28, 164, 132, "1  Ingress"),
        (188, 28, 164, 132, "2  Slots"),
        (360, 28, 164, 132, "3  Verify"),
    )
    for x, y, w, h, _title in panels:
        commands.append("0.93 0.95 0.97 rg")
        commands.append(f"{x} {y} {w} {h} re f")
        commands.append("0.18 0.28 0.40 RG")
        commands.append(f"{x} {y} {w} {h} re S")
    # Arrows between panels.
    commands.append("0.20 0.32 0.45 RG")
    commands.append("1.4 w")
    commands.append("180 94 m 188 94 l S")
    commands.append("184 98 m 188 94 l 184 90 l S")
    commands.append("352 94 m 360 94 l S")
    commands.append("356 98 m 360 94 l 356 90 l S")

    lines = [
        (24, 142, "1  Multi-stream ingress"),
        (24, 124, "Up to 24 local lanes"),
        (24, 108, "Adaptive stride"),
        (24, 92, "N<=4: stride 2"),
        (24, 76, "else min(2+floor(N/4), 8)"),
        (24, 56, "Mask head joints 0-4"),
        (24, 40, "Drop the raster"),
        (196, 142, "2  Resident slots"),
        (196, 124, "Anonymous skeleton V_t"),
        (196, 108, "COCO-17, y downward"),
        (196, 92, "Hips 11-12, shoulders 5-6"),
        (196, 72, "invoke_resident_model_slot"),
        (196, 56, "Weights are not in-repo"),
        (196, 40, "Area gate, then score"),
        (368, 142, "3  Consensus + kinematics"),
        (368, 124, "Streak reaches 3 frames"),
        (368, 108, "Descent memory 2.0 s"),
        (368, 92, "Fall, then 60 s lying"),
        (368, 76, "Clear when off the floor"),
        (368, 56, "SQLite stores the label"),
        (368, 40, "not the face pixels"),
    ]
    commands.append("BT")
    commands.append("/F1 8 Tf")
    commands.append("0.12 0.16 0.22 rg")
    for x, y, text in lines:
        commands.append(f"1 0 0 1 {x} {y} Tm")
        commands.append(f"({_escape(text)}) Tj")
    commands.append("ET")
    return "\n".join(commands) + "\n"


def _build(path: Path = OUT) -> Path:
    stream = _stream().encode("latin-1")
    parts: list[bytes] = [b"%PDF-1.4\n"]
    offsets: list[int] = []

    def obj(index: int, data: bytes) -> None:
        offsets.append(sum(len(part) for part in parts))
        parts.append(f"{index} 0 obj\n".encode("ascii"))
        parts.append(data)
        if not data.endswith(b"\n"):
            parts.append(b"\n")
        parts.append(b"endobj\n")

    obj(1, b"<< /Type /Catalog /Pages 2 0 R >>")
    obj(2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    obj(
        3,
        (
            "<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 {PAGE_W} {PAGE_H}] "
            "/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        ).encode("ascii"),
    )
    obj(4, f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream")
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
    return path


def main() -> None:
    path = _build()
    print(path)


if __name__ == "__main__":
    main()
