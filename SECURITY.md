# Security

Use the repository's **Security → Report a vulnerability** option for sensitive
reports when it is available. If it is unavailable, open an issue requesting a
private contact channel and omit exploit details, credentials and private logs.

Include the affected revision, component, Python and runtime versions, an impact
description and a minimal synthetic reproducer through the private channel.
Remove training data, credentials, host names and absolute paths from diagnostics.

Attention Gym discovers installed backend entry points during import. Install
only trusted plugins. The optional native build compiles third-party sources,
loads a shared library and adds FLA-NPU overlays that affect the whole process.
Use a dedicated environment and review pinned revisions and checksums before
building. Never run build scripts from untrusted pull requests on a machine
with credentials or device access.
