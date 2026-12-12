# <script_name>.py

> Copy this template for each new utility, fill in every section, delete the guidance in
> *italics*, then run:
> `jaz-forge generate --spec-file docs/spec-template.md -o <script_name>.py`
>
> For `jaz-forge improve`, describe the change instead and pass it with
> `jaz-forge improve <script_name>.py --goal-file <goal>.md`.

## Purpose

*One or two sentences: what the script does, who runs it, and the problem it solves.*

## CLI Interface

*Positional arguments and flags, with types and defaults. Give an example command.*

```text
python <script_name>.py [-h] ...
```

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| | | | |

## Behavior & Algorithm

*The key logic, step by step. Performance requirements (input size, time, memory).
How errors are handled (invalid input, missing files, bad arguments).*

## Output & Exit Codes

*What goes to stdout and what to stderr. The output format (plain text, JSON, CSV) and
its schema. Exit codes, e.g. `0` success, `1` runtime error, `2` usage error.*

## Dependencies & Environment

*Python version (e.g. 3.11+). Standard library only, or the allowed third-party packages.
Any files, environment variables or platforms it needs.*

## Security

*Which inputs are untrusted (command-line arguments, files, network data) and how they are
validated. Anything the script must never do, such as run a shell, write outside a given
directory, or log secrets. Defaults apply unless you say otherwise: no `eval`/`exec`/`pickle`,
list-form `subprocess` without `shell=True`, parameterized SQL, `tempfile` for temporary
files, `secrets` for tokens, SHA-256+ hashes, timeouts and TLS verification on network calls.*

## Edge Cases

*Empty input, very large input, Unicode, duplicates, missing or unreadable files, and so on.*

## Required Tests

*The behaviors the pytest suite must cover, one per line. For example:
`--help` exits 0; the normal case gives the expected output; each edge case above.*
