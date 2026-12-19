# Vendored copy of LingBot-Touch

- Upstream: https://github.com/Robbyant/lingbot-touch
- Commit: `dec8025` ("Add citation for research article in README"), package version 0.5.0
- License: Apache-2.0 (`LICENSE`, `THIRD_PARTY_NOTICES.md`, kept unchanged)
- Copied unmodified, except that `paper/` (the 19 MB article PDF) was left out.
- Model weights are not part of the source repository; download `lingbot-touch-tiny`
  (`config.json` + `encoder.pt`) into `checkpoints/lingbot-touch-tiny/` as described in
  `doc/tactile_integration.md` section 3.

Do not edit files here. To update, replace the whole directory with a newer upstream commit and
change the commit above.

Install into this repository's environment without dependencies (LingBot-Touch pins
`torch==2.11.0` and `numpy==2.4.4`, which conflict with this repository):

```bash
pip install --no-deps --no-build-isolation -e third_party/lingbot-touch
```

This provides the top-level packages `tactile_jepa_inference` and `data_interfaces`.

The files were exported with `git -c core.autocrlf=false archive`, and `.gitattributes` marks this
directory `-text`. Keep it that way: the JSON assets in `data_interfaces/data/` are single-line files
checked by sha256 at import time, and a Windows checkout with `core.autocrlf=true` turns their final
`\n` into `\r\n`, which fails the check ("Native sampling map asset checksum mismatch").
