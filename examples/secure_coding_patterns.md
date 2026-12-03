# Secure Coding Patterns

Short before/after examples (Python) of patterns Trapeze should prefer.

## 1. SQL injection: parameterize
```python
# Bad
cur.execute(f"SELECT * FROM users WHERE name = '{name}'")
# Good
cur.execute("SELECT * FROM users WHERE name = ?", (name,))
```

## 2. Secrets: read from the environment, never hardcode
```python
# Bad
API_KEY = "sk-live-abc123"
# Good
import os
API_KEY = os.environ["API_KEY"]
```

## 3. Deserialization: avoid pickle on untrusted data
```python
# Bad
obj = pickle.loads(data)
# Good
import json
obj = json.loads(data)   # then validate the schema
```

## 4. Path traversal: resolve and confine
```python
from pathlib import Path
base = Path("/srv/files").resolve()
target = (base / user_path).resolve()
if not target.is_relative_to(base):
    raise PermissionError("path escapes base directory")
```

## 5. Command execution: no shell with user input
```python
# Bad
os.system(f"ping {host}")
# Good
subprocess.run(["ping", "-c", "1", host], check=True)  # validate host first
```

## 6. Passwords: use a slow, salted hash
```python
import hashlib, os
salt = os.urandom(16)
digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
```

## 7. Input validation: allow-list, fail closed
Validate type, length, and format at the boundary; reject by default.

## 8. Errors: no sensitive details to clients
Log details server-side; return a generic message to the caller.
