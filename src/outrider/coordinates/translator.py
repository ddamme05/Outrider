"""Convert source ranges into valid GitHub diff-comment locations.

Helpers reject missing patch lines, invalid ranges and locations outside the
changed side with typed coordinate errors. Raw syntax-node inputs belong to
ast_facts/; this module works with source ranges and patch data.

See DECISIONS.md#006 and docs/trust-boundaries.md §5
(coordinates-module-is-sole-translator).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from outrider.coordinates.diff_parser import _parse_and_match, validate_diff_path
from outrider.coordinates.errors import CoordinateError, CoordinateErrorKind

if TYPE_CHECKING:
    from unidiff.patch import PatchedFile


class GitHubCommentLocation(BaseModel):
    """Output of coordinate translation per docs/spec.md §7.2.

    Both translators return a single reviewable line. The byte-span translator
    uses the start of the span. The publisher can prefer a cited line within
    the finding's range. Both leave `start_line` and `start_side` unset.

    `file_path` is treated as opaque at the type layer — format validation
    (relative-only, no `..` traversal, no shell metacharacters) is
    `validate_diff_path()`'s job per docs/spec.md §10.1. Constructing
    `GitHubCommentLocation` with an unvalidated path is a caller-side
    contract violation, not a model-level error.
    """

    model_config = ConfigDict(extra="forbid")

    file_path: str
    line: int = Field(ge=1)
    side: Literal["LEFT", "RIGHT"]
    start_line: int | None = Field(default=None, ge=1)
    start_side: Literal["LEFT", "RIGHT"] | None = None

    @model_validator(mode="after")
    def _enforce_multiline_pairing(self) -> Self:
        # start_line and start_side are paired: both set, or both None.
        if (self.start_line is None) != (self.start_side is None):
            raise ValueError(
                "GitHubCommentLocation: start_line and start_side must both be set or both be None"
            )
        if self.start_line is not None:
            # Multi-line range points upward to `line`.
            if self.start_line > self.line:
                raise ValueError(
                    f"GitHubCommentLocation: start_line ({self.start_line}) must "
                    f"be <= line ({self.line})"
                )
            # Multi-line range stays on a single side. GitHub's review API rejects
            # mixed-side multi-line comments with an opaque 422; catching it here
            # makes the failure local to model construction.
            if self.start_side != self.side:
                raise ValueError(
                    f"GitHubCommentLocation: start_side ({self.start_side!r}) must "
                    f"equal side ({self.side!r}) for multi-line comments"
                )
        return self


def tree_sitter_to_github(
    *,
    file_path: str,
    byte_start: int,
    byte_end: int,
    head_content: str,
    patch: str,
) -> GitHubCommentLocation:
    """Convert a tree-sitter byte span to a GitHub review comment location.

    Returns the line number and `side="RIGHT"` for posting (V1 produces
    head-side comments only; LEFT-side commenting on deleted base-only
    content is out of V1 scope per the §5.6 signature, which accepts only
    `head_content`).

    Raises `CoordinateError` if the span does not map to a reviewable line
    (e.g., the span is in unchanged code outside any hunk, the file is not
    present in the patch, or the byte offsets are out of bounds).

    Per docs/spec.md §5.6 — V1 returns single-line locations only;
    multi-line spans collapse to the line containing `byte_start`.

    `file_path` is validated via `validate_diff_path()` BEFORE any path
    reaches the GitHub comment API or is stored in the returned
    `GitHubCommentLocation`, per the `paths-validated-before-use`
    invariant (docs/spec.md §10.1, security-critical).
    """
    validated_path = validate_diff_path(file_path)
    head_bytes = head_content.encode("utf-8")
    _validate_byte_span(byte_start, byte_end, len(head_bytes))

    head_line = _byte_offset_to_line(head_bytes, byte_start)
    return _location_in_hunk(validated_path, patch, head_line)


def _location_in_hunk(
    validated_path: str, patch: str, head_line: int, *, quoted_line: int | None = None
) -> GitHubCommentLocation:
    matched_file = _find_patched_file(patch, validated_path)
    for hunk in matched_file:
        # target_start / target_length give the 1-indexed head-side line range
        # (added + context lines; deletions don't count toward target_length).
        hunk_end = hunk.target_start + hunk.target_length
        if hunk.target_start <= head_line < hunk_end:
            if quoted_line is not None and head_line < quoted_line < hunk_end:
                head_line = quoted_line
            return GitHubCommentLocation(
                file_path=validated_path,
                line=head_line,
                side="RIGHT",
            )

    raise CoordinateError(
        f"head line {head_line} for file {validated_path!r} is not in any hunk's "
        f"reviewable range (span is in unchanged code within a diffed file)",
        kind=CoordinateErrorKind.UNCHANGED_REGION,
    )


def query_span_to_source_lines(
    *,
    byte_start: int,
    byte_end: int,
    head_content: str,
) -> tuple[int, int]:
    """Convert a `QueryMatchSpan` byte envelope to a 1-indexed INCLUSIVE source
    line range `(line_start, line_end)`.

    The OBSERVED-tier producer's bridge from `ast_facts.QueryMatchSpan` (byte
    offsets) to `ReviewFinding.line_start`/`line_end` (source lines), so byte→line
    math never inlines at the analyze call site (trust boundary #3).

    Half-open input: `byte_end` is EXCLUSIVE (one-past-the-last byte, matching
    tree-sitter and `QueryMatchSpan`), so `line_end` is the line of the last
    CONTENT byte (`byte_end - 1`); deriving it from `byte_end` directly would
    spill onto the next line when a span ends exactly at a `\\n`.

    Requires a NON-EMPTY span (`byte_start < byte_end`). `QueryMatchSpan` admits
    `byte_start == byte_end` (its validator rejects only `byte_end < byte_start`),
    but a zero-width match has no reviewable line range and would underflow
    `byte_end - 1`; it raises `CoordinateError(kind=BYTE_OFFSET_INVALID)`.
    Out-of-bounds offsets raise the same kind via `_validate_byte_span`.

    See `DECISIONS.md#047`.
    """
    if byte_end <= byte_start:
        raise CoordinateError(
            f"query span must be non-empty: byte_end {byte_end} must be > "
            f"byte_start {byte_start} (a zero-width OBSERVED match span has no "
            f"reviewable source-line range)",
            kind=CoordinateErrorKind.BYTE_OFFSET_INVALID,
        )
    head_bytes = head_content.encode("utf-8")
    _validate_byte_span(byte_start, byte_end, len(head_bytes))
    line_start = _byte_offset_to_line(head_bytes, byte_start)
    line_end = _byte_offset_to_line(head_bytes, byte_end - 1)
    return (line_start, line_end)


# ----------------------------------------------------------------------------
# Internal helpers — package-private, no boundary surface
# ----------------------------------------------------------------------------


def _validate_byte_span(byte_start: int, byte_end: int, head_byte_length: int) -> None:
    """Reject out-of-bounds or inverted byte spans with a CoordinateError.

    Half-open interval semantics matching tree-sitter's
    `Node.start_byte` / `Node.end_byte`:
    - `byte_start ∈ [0, head_byte_length)` — start is inclusive on the
      first byte; `byte_start == head_byte_length` is "starts at EOF"
      and rejected because there is no reviewable byte at that offset
      (would otherwise map to a ghost line past the last real line on
      newline-terminated files).
    - `byte_end ∈ [byte_start, head_byte_length]` — end is exclusive,
      so `byte_end == head_byte_length` is in-bounds (canonical
      one-past-the-last-byte for spans that run to EOF).

    Empty files (`head_byte_length == 0`) have no reviewable bytes;
    every span is rejected by the `byte_start >= head_byte_length` rule.
    """
    if byte_start < 0 or byte_start >= head_byte_length:
        raise CoordinateError(
            f"byte_start {byte_start} out of bounds for head_content ({head_byte_length} bytes)",
            kind=CoordinateErrorKind.BYTE_OFFSET_INVALID,
        )
    if byte_end > head_byte_length:
        raise CoordinateError(
            f"byte_end {byte_end} out of bounds for head_content ({head_byte_length} bytes)",
            kind=CoordinateErrorKind.BYTE_OFFSET_INVALID,
        )
    if byte_end < byte_start:
        raise CoordinateError(
            f"byte_end {byte_end} must be >= byte_start {byte_start} (half-open interval)",
            kind=CoordinateErrorKind.BYTE_OFFSET_INVALID,
        )


def _byte_offset_to_line(head_bytes: bytes, byte_offset: int) -> int:
    """Return the 1-indexed line number containing `byte_offset` in `head_bytes`.

    Uses git-diff line semantics: a line is delimited by `\\n` (LF). `\\r\\n`
    is treated as `\\n` (the `\\r` is just data preceding the LF). Lone `\\r`
    mid-content is NOT a line terminator — git diff agrees, so this function
    aligns with `unidiff.Hunk.target_start`'s line numbering.

    UTF-8 byte offsets land on character boundaries per tree-sitter's invariant,
    so the byte slice is safe.
    """
    return head_bytes[:byte_offset].count(b"\n") + 1


def _line_to_byte_offset(head_bytes: bytes, line_number: int) -> int:
    """Inverse of `_byte_offset_to_line`: return the byte offset of the FIRST
    byte of line `line_number` (1-indexed) in `head_bytes`.

    Used by `source_line_to_github` to translate a `ReviewFinding`'s line
    coords to the byte coords the tree-sitter translation path consumes.

    Line 1 → byte 0. Line N (N ≥ 2) → byte just after the (N-1)th `\\n`.
    A `line_number` beyond the last line raises `CoordinateError(kind=
    BYTE_OFFSET_INVALID)` — the caller has a finding pointing past EOF,
    which is a producer-side bug (model hallucinated line number OR
    head_content drifted from the version the finding was anchored
    against).
    """
    if line_number < 1:
        raise CoordinateError(
            f"line_number {line_number} must be >= 1 (1-indexed source lines)",
            kind=CoordinateErrorKind.BYTE_OFFSET_INVALID,
        )
    if line_number == 1:
        return 0
    # Find the position right after the (line_number - 1)th newline.
    newlines_needed = line_number - 1
    pos = 0
    for _ in range(newlines_needed):
        next_newline = head_bytes.find(b"\n", pos)
        if next_newline == -1:
            raise CoordinateError(
                f"line_number {line_number} exceeds source-line count "
                f"({head_bytes.count(b'\\n') + 1} lines in head_content)",
                kind=CoordinateErrorKind.BYTE_OFFSET_INVALID,
            )
        pos = next_newline + 1
    return pos


def source_line_to_github(
    *,
    file_path: str,
    line_start: int,
    line_end: int,
    head_content: str,
    patch: str,
    evidence: str | None = None,
) -> GitHubCommentLocation:
    """Place a comment on the reported range, preferring a unique cited line in its hunk.

    Both ends of the reported range must exist, and its first line must be reviewable.
    The optional quote can refine placement only within that range. Callers with
    a line-specific suggested replacement keep the original anchor.
    """
    head_bytes = head_content.encode("utf-8")
    byte_start = _line_to_byte_offset(head_bytes, line_start)
    if line_end < line_start:
        raise CoordinateError(
            f"line_end {line_end} must be >= line_start {line_start}",
            kind=CoordinateErrorKind.BYTE_OFFSET_INVALID,
        )
    # Prove line_end exists and contains text before treating the next-line
    # lookup's EOF as legitimate. Otherwise a past-EOF range could be clamped
    # into a comment. A reachable trailing empty line is also not commentable.
    byte_at_line_end = _line_to_byte_offset(head_bytes, line_end)
    if byte_at_line_end >= len(head_bytes):
        raise CoordinateError(
            f"line_end {line_end} has no content in head_content "
            f"({len(head_bytes)} bytes total); cannot anchor inline comment "
            f"past the last content line",
            kind=CoordinateErrorKind.BYTE_OFFSET_INVALID,
        )
    quoted_line = None
    if evidence and line_start < line_end and evidence.partition("\n")[0].strip():
        quote = evidence.encode("utf-8")
        offset = head_bytes.find(quote)
        if offset > byte_start and head_bytes.find(quote, offset + 1) == -1:
            candidate = _byte_offset_to_line(head_bytes, offset)
            if candidate <= line_end:
                quoted_line = candidate
    return _location_in_hunk(
        validate_diff_path(file_path), patch, line_start, quoted_line=quoted_line
    )


def _find_patched_file(patch: str, file_path: str) -> PatchedFile:
    """Return the `PatchedFile` matching `file_path`, or raise if absent.

    `_parse_and_match` owns the hunks-only normalization, the parse, the path
    match and the malformed / duplicate-entry rejections. This function adds
    only the `FILE_NOT_IN_PATCH` policy: unlike the membership queries, which
    answer with `False` or `None`, a translation request for a file the patch
    does not carry is an error.
    """
    patchset, matched_file = _parse_and_match(patch, file_path)
    if matched_file is None:
        raise CoordinateError(
            f"file_path {file_path!r} is not present in the patch ({len(patchset)} files in patch)",
            kind=CoordinateErrorKind.FILE_NOT_IN_PATCH,
        )
    return matched_file
