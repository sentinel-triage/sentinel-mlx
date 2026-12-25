# Example collection

One session, two cameras, two annotated frames, to show the formats. The checksums are
placeholders and there are no frame files, so `validate` passes without `--hash` only.

- P001 lies prone with an `immediate` START call.
- P002 stands with a `delayed` call, an urgent condition that posture alone would not reveal.
- P003 is a responder who consented to research use only, so `package` would leave out every
  frame P003 appears in.
- The second frame has nobody in it. It is kept, because empty frames measure false boxes.

```bash
python ../sentinel_mci.py validate .
```
