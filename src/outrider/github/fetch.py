# Per-file content fetch helper for intake — vendor wrapper.
"""Fetch PR metadata, then individual file contents for intake.

Intake compares the queued commits and fetches file contents in parallel.
fetch_file_content_at validates
paths before the SDK call (paths-validated-before-use) and bounds encoded and
decoded content allocations. Vendor access stays here, outside the agent nodes
(vendor-sdks-only-in-wrappers).
"""

from __future__ import annotations

import base64
import binascii
from typing import TYPE_CHECKING, Any

from outrider.coordinates.diff_parser import validate_diff_path

if TYPE_CHECKING:
    from outrider.github.auth import InstallationGitHubClient

__all__ = [
    "fetch_file_content_at",
    "compare_review_files",
    "list_pr_files",
]


# Per-file decoded content cap (1 MB) per the intake-and-webhook spec's
# pre-flight + per-file gate. GitHub's contents API itself caps at 1 MB
# decoded for the inline-base64 path; larger files return a different
# response shape (git_url for a Blob fetch) and we treat them as oversize.
_PER_FILE_CONTENT_CAP_BYTES = 1_000_000


async def list_pr_files(
    gh: InstallationGitHubClient,
    *,
    owner: str,
    repo: str,
    pull_number: int,
    per_page: int = 31,
) -> list[Any]:
    """List one page of files from the currently visible pull request."""
    response = await gh.rest.pulls.async_list_files(owner, repo, pull_number, per_page=per_page)
    return list(response.parsed_data)


async def compare_review_files(
    gh: InstallationGitHubClient, *, owner: str, repo: str, base_sha: str, head_sha: str
) -> tuple[str, list[Any]]:
    """Return the diff parent and changed files for the queued commits.

    GitHub includes up to 300 files on page one of a comparison. Even the
    largest supported intake limit (99 files) can detect an overflow there.
    The page size applies to commits, whose history intake does not need.
    """
    response = await gh.rest.repos.async_compare_commits(
        owner, repo, f"{base_sha}...{head_sha}", page=1, per_page=1
    )
    comparison = response.parsed_data
    if not isinstance(comparison.files, list):
        raise ValueError("GitHub comparison omitted its first-page file list")
    diff_base_sha = comparison.merge_base_commit.sha
    if not diff_base_sha:
        raise ValueError("GitHub comparison omitted its merge base SHA")
    return diff_base_sha, comparison.files


async def fetch_file_content_at(
    gh: InstallationGitHubClient,
    *,
    owner: str,
    repo: str,
    path: str,
    ref: str,
) -> bytes | None:
    """Return validated inline-base64 file bytes at ref, or None when unusable.

    Validate the path before requesting content. Directories, non-base64 responses,
    malformed base64, and oversized payloads return None. CoordinateError and SDK
    request failures propagate; intake owns their skip or failure handling.
    """
    # Path validation is the security-critical pre-call gate. The
    # validator returns the normalized path; we use the normalized form
    # for the githubkit call so the API request can't carry traversal
    # or shell-metacharacter content even if a buggy caller constructed
    # the path from raw payload strings.
    safe_path = validate_diff_path(path)

    resp = await gh.rest.repos.async_get_content(
        owner,
        repo,
        safe_path,
        ref=ref,
    )
    data = resp.parsed_data

    # `async_get_content` returns a union: ContentFile (for a file),
    # list[ContentDirectoryItems] (for a directory), ContentSymlink,
    # ContentSubmodule. Only ContentFile carries inline content; the
    # others are out-of-scope for intake.
    if isinstance(data, list):
        # Directory listing — caller asked for a path that GitHub
        # considers a directory.
        return None

    # ContentFile / ContentSymlink / ContentSubmodule all have these
    # attributes but only ContentFile populates content + encoding.
    encoding = getattr(data, "encoding", None)
    content_b64 = getattr(data, "content", None)
    if encoding != "base64" or content_b64 is None:
        # ContentSymlink, ContentSubmodule, or the no-content shape that
        # GitHub returns for files larger than 1 MB (where `content` is
        # an empty string and `encoding` is "none").
        return None

    # Pre-decode size cap: base64 expands ~4/3, so a 1 MB decoded cap
    # bounds the encoded form to ~1.4 MB. A 2× safety margin
    # (2_000_000 bytes encoded) covers `\n`-padded GitHub responses while
    # rejecting pathological inputs BEFORE the decode allocation. This
    # is the load-bearing defense — a hostile or compromised upstream
    # returning a multi-MB `content` string would otherwise force a
    # multi-MB UTF-8 buffer to be allocated before the post-decode cap
    # at line below catches it.
    if len(content_b64) > _PER_FILE_CONTENT_CAP_BYTES * 2:
        return None

    # GitHub's contents API wraps inline base64 at ~60 chars with `\n`
    # separators. Strip them BEFORE strict validation — otherwise
    # `validate=True` raises `Only base64 data is allowed` on every real
    # response (the pre-decode size cap above explicitly accounts for
    # wrapping, so the two halves of the contract have to agree).
    # `\r` is stripped too for defense against CRLF intermediate proxies;
    # GitHub itself uses `\n` only.
    #
    # `validate=True` on the normalized form raises on non-base64 bytes
    # rather than silently stripping them. `validate=False` (the original
    # shape pre-1e59980) would have let an upstream returning
    # `<valid base64><garbage>=` succeed by discarding the garbage,
    # expanding our attack surface. Strip-newlines-then-strict-validate
    # preserves the security gate while accepting GitHub's wire format.
    # `binascii.Error → None` so caller treats as skip.
    normalized_b64 = content_b64.replace("\n", "").replace("\r", "")
    try:
        decoded = base64.b64decode(normalized_b64, validate=True)
    except binascii.Error:
        return None

    if len(decoded) > _PER_FILE_CONTENT_CAP_BYTES:
        # Belt-and-suspenders: even after the pre-decode gate, enforce
        # the cap on the decoded form. Caller maps to SkipReason.OVERSIZED.
        return None

    return decoded
