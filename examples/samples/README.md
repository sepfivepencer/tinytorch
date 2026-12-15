# Sample clips

`yes.wav`, `no.wav` and `go.wav` are three clips from the **test split** of the Speech
Commands dataset v0.02 (Warden, 2018, `*/bb05582b_nohash_3.wav`), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They let the notebook and the
demo run without downloading the full 2.3 GB dataset:

```bash
python examples/wakeword_demo.py --wav examples/samples/yes.wav
```
