# Packaging plan (compiled builds)

The test build is Python source: readable by anyone. That is fine for a
public test, but it is not architecture protection. Options, weakest to
strongest:

1. **PyInstaller** — single-file executable. Stops casual reading;
   bytecode/strings are extractable with common tools.
2. **Nuitka** — compiles Python to C/native. Raises the bar; strings and
   behaviour remain observable.
3. **Cython** — compile hot/loader modules to native extensions; keep a
   thin Python shell.
4. **Native runtime** — reimplement loader + inference in a compiled
   language, strip symbols, ship no source. Strongest practical option.

What remains exposed in every option:

- The `.sfw` weights file itself (anyone holding it can parse bytes,
  hashes, and embedded metadata; obfuscation/encryption only delays).
- Observable behaviour (inputs/outputs, timing, memory use).
- Strings embedded in binaries (use minimal strings, no internal names
  in UI/errors/logs — already done in the test build).
- Third-party runtime components and their licenses.

Do not claim architecture secrecy for source or PyInstaller builds.
