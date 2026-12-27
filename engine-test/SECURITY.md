# Security notes

- Validation is fail-closed: header, manifest hash, payload hash,
  per-file and per-tensor hashes, counts, and bounds are checked before
  any loading. Any mismatch rejects the file with a generic error.
- Embedded file names are allowlisted basenames only. Path traversal
  (`../`, absolute paths, nested dirs) is rejected, extraction goes to a
  fresh temporary directory, and duplicates are rejected.
- Manifest is data only (JSON). It is never evaluated. Unknown model
  kinds are rejected.
- Code execution from a model file is prevented: `trust_remote_code`
  is explicitly `False` everywhere, weights load via safetensors (no
  pickle), and no embedded scripts/templates are executed. Chat
  template rendering uses the tokenizer's template with user text as
  data.
- Errors/logs/UI show no internal structure: inspect prints only file
  name, size, and status; load/validation errors are generic.
- Resource limits: manifest size cap, offset/size bounds checked
  against file size before hashing/extraction.

Residual risks: a valid model file still contains weights that its
holder can inspect; generation quality/safety is the model's, not the
launcher's; dependency vulnerabilities are inherited from the Python
runtime stack.
