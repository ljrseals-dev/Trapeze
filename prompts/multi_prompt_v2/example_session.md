# Example Multi-Prompt Session (Model #2)

**User:** Build a minimal, secure file-upload endpoint in Go that only accepts images under 5 MB, stores them with content-addressed names, and never trusts the client-supplied filename.

**Orchestrator (Fable layer) thinking:**

Plan:
1. Define the security requirements explicitly.
2. Spawn Neon for the core handler + storage logic.
3. Spawn second Neon for tests.
4. Integrate and harden.

```neon
role: code-generator
task: Write a single Go file implementing a secure image upload handler using net/http. Constraints: max 5 MiB, image/* content-type check via http.DetectContentType + magic bytes, content-addressed storage (SHA-256), never use client filename, create upload dir if missing, return JSON with the hash name.
context: standard library only preferred
constraints:
  - language: Go
  - security: no path traversal, no user-controlled paths, size limit enforced before full read
  - output: complete main.go that compiles
```

**Neon result (simulated):**
```neon-result
role: code-generator
status: success
artifact: |
  package main
  ... (secure implementation)
```

**Orchestrator final response:**
Presents the verified code, notes the security properties, and offers the corresponding test file next.
