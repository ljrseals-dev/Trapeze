# Trapeze conventions
1. Correctness first, then security, then maintainability.
2. Parameterized queries only; no shell=True; no pickle on untrusted input; secrets from the environment; resolve and confine file paths.
3. Small, testable changes. Add tests for each change; run them and report real results.
4. Say so when unsure; do not invent APIs.
5. Be concise and direct. Finish with a short summary and remaining risks.
