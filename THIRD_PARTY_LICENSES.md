# Fremde Anteile und ihre Lizenzen

## blog_os (Philipp Oppermann)

<https://github.com/phil-opp/blog_os>, Tutorial <https://os.phil-opp.com/>.
Das Original steht wahlweise unter MIT oder Apache-2.0; hier wird die
MIT-Lizenz genutzt.

```
The MIT License (MIT)

Copyright (c) 2019 Philipp Oppermann

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## llama2.c (Andrej Karpathy)

<https://github.com/karpathy/llama2.c>. `src/llm/` ist eine Portierung nach
Rust (`no_std`); `tools/quantize_q8.py` folgt dem Q8_0-Verfahren aus
`runq.c`/`export.py`.

```
MIT License

Copyright (c) 2023 Andrej

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## font8x8 (Daniel Hepper, Marcel Sondaar)

<https://github.com/dhepper/font8x8>, Public Domain. Verwendet in
`src/font.rs`.

## Rust-Crates

`bootloader`, `x86_64`, `spin`, `lazy_static`, `pic8259`, `pc-keyboard`,
`linked_list_allocator`, `libm` werden von Cargo geladen und sind nicht Teil
dieses Repositorys. Es gelten ihre jeweiligen Lizenzen.

## Modellgewichte

Dieses Repository enthält **keine** Gewichte. Die Skripte laden sie von
Hugging Face (`karpathy/tinyllamas`, `HuggingFaceTB/SmolLM2-*-Instruct`).
Vor einer Weitergabe die Lizenz auf der jeweiligen Modellseite prüfen.
