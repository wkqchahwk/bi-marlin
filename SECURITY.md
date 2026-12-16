# Security Policy

## Reporting a vulnerability

Please report security issues **privately** — do not open a public issue.

- Preferred: use GitHub's private vulnerability reporting
  (*Security → Report a vulnerability* on this repository):
  https://github.com/wkqchahwk/bi-marlin/security/advisories/new

We will acknowledge receipt and coordinate a fix and disclosure timeline
with you.

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | ✅ (current release line) |
| < 0.1.0 | ❌ |

## Notes

- bi-marlin is a CUDA kernel: importing/building it compiles and loads
  native CUDA code. Only run it with checkpoints and inputs you trust,
  and only build it in environments where running local native code is
  acceptable.
- The kernel itself performs no network access; any network use comes
  from the surrounding application (e.g. vLLM), not from bi-marlin.
