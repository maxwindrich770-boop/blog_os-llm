# blog_os-llm

Ein kleiner x86_64-Kernel in Rust (`no_std`), der in QEMU bootet, einen
einfachen Desktop mit Maus und Terminal zeigt und **Sprachmodelle direkt im
Kernel ausführt**, ohne darunterliegendes Betriebssystem.

Es ist ein Lernprojekt, kein benutzbares Betriebssystem. Den größten Teil des
Codes hat eine KI geschrieben, siehe [KI-Einsatz](#ki-einsatz).

![Chat mit SmolLM2-135M im Kernel-Terminal](docs/messungen/smollm2-135M-q8.png)

## Was er kann

- Booten, Interrupts (Timer, Tastatur, Maus), Double-Fault-Handler mit eigenem Stack
- Paging und ein 2-GiB-Heap
- Grafik 1800×1169 mit 16 Farben, Fenster, Icons, Drag-and-drop, Texteditor
- Ein Dateisystem im RAM, das auf eine Disk-Datei (`fs.img`) gesichert wird
- Eine Shell: `help`, `ls`, `cd`, `cat`, `mkdir`, `cp`, `mv`, `rm`, `write`, …
- LLM-Inferenz: `llm list`, `llm run <name>`, `llm info`, `llm stop`
  (f32 und int8-quantisiert, zwei Tokenizer, Top-p-Sampling)

## Aufbau

| Datei | Aufgabe |
|---|---|
| `src/main.rs` | Startreihenfolge und Hauptschleife |
| `src/gdt.rs`, `src/interrupts.rs`, `src/pit.rs` | CPU-Tabellen, Interrupts, 60-Hz-Timer |
| `src/memory.rs`, `src/allocator.rs` | Seitentabellen und Heap |
| `src/ata.rs`, `src/llmdisk.rs` | Disk-Treiber und Modell-Disk |
| `src/llm/model.rs` | Transformer (Vorwärtsdurchlauf) |
| `src/llm/tokenizer.rs`, `sampler.rs` | Text ↔ Token, Wahl des nächsten Tokens |
| `src/llm/job.rs` | Ablauf: laden, ein Token pro Schritt, stoppen |
| `src/desktop.rs`, `src/vga.rs`, `src/font.rs` | Oberfläche und Grafik |
| `src/shell.rs`, `src/fs.rs` | Befehle und Dateisystem |
| `src/mouse.rs`, `src/vga_buffer.rs` | PS/2-Maus, Textmodus beim Start |
| `tools/` | Host-Skripte: Modelle laden und umwandeln, QEMU fernsteuern |

So läuft eine Eingabe durch den Kernel:

```
Tastatur-Interrupt → Shell → legt nur einen Auftrag ab
Hauptschleife      → job::step() → Tokenizer → Model::forward → Sampler
                     (ein Token pro Durchlauf) → Terminal
Timer-Interrupt    → zeichnet 60-mal pro Sekunde, was sich geändert hat
```

Die Modelle liegen auf einer eigenen virtuellen Festplatte
(`models/models.img`, Format „LLMS“: Inhaltsverzeichnis, danach die Dateien
auf Sektorgrenzen). Der Kernel hat kein Netzwerk; heruntergeladen und
umgewandelt wird auf dem Host.

## Bauen und starten

Getestet nur auf macOS (Apple Silicon). Nötig:

- [rustup](https://rustup.rs) — `rust-toolchain.toml` wählt Nightly samt
  `rust-src` und `llvm-tools-preview`
- `cargo install bootimage` (getestet: 0.10.4)
- QEMU: `brew install qemu`
- Python 3 und `curl`; zum Quantisieren zusätzlich `pip install numpy`
- genug RAM: QEMU wird mit `-m 4G` gestartet

```bash
# Leere Dateisystem-Disk anlegen (einmalig; unter Linux: bs=1M)
dd if=/dev/zero of=fs.img bs=1m count=1

# Mindestens ein Modell installieren, sonst fehlt QEMU die Modell-Disk
python3 tools/llm_install.py install stories15M

# Bauen und in QEMU starten
cargo run
```

Im Terminal-Fenster des Kernels: `llm run stories15M`, dann einen Satzanfang
tippen.

Weitere Modelle:

```bash
python3 tools/llm_install.py install stories260K   # auch: stories42M, stories110M
python3 tools/quantize_q8.py stories15M            # ergibt stories15M-q8
python3 tools/export_hf.py smollm2-135M            # Chat-Modell, ergibt smollm2-135M-q8
```

`cargo build` allein erzeugt kein neues Boot-Image; zum Testen ohne Fenster
erst `cargo bootimage`, dann die Skripte in [`tools/qtest/`](tools/qtest/).

## Messwerte

Gemessen am 01.01.2027 auf einem Apple M5 Pro (macOS 27.3) mit QEMU 11.0.2.
**Ein Lauf je Modell**, keine Mittelwerte. Alle Zahlen zeigt der Kernel selbst
an; der Modellname führt zum Bildschirmfoto.

| Modell | Gewichte | Datei | Laden | Antwort (Tokens) | Dauer | Tokens/s |
|---|---|---|---|---|---|---|
| [stories260K](docs/messungen/stories260K.png) | f32 | 1.031 KB | < 1 s | 311 | 2 s | 154,2 |
| [stories260K-q8](docs/messungen/stories260K-q8.png) | int8 | 509 KB | < 1 s | 322 | 2 s | 124,6 |
| [stories15M](docs/messungen/stories15M.png) | f32 | 59.390 KB | 6 s | 196 | 19 s | 10,1 |
| [stories15M-q8](docs/messungen/stories15M-q8.png) | int8 | 16.700 KB | 1 s | 229 | 24 s | 9,2 |
| [stories110M-q8](docs/messungen/stories110M-q8.png) | int8 | 113.703 KB | 11 s | 142 | 97 s | 1,4 |
| [smollm2-135M-q8](docs/messungen/smollm2-135M-q8.png) | int8 | 139.673 KB | 15 s | 9 | 36 s | 0,2 * |
| [smollm2-360M-q8](docs/messungen/smollm2-360M-q8.png) | int8 | 375.603 KB | 41 s | 81 | 257 s | 0,3 * |

Eingaben: „Once upon a time“ (stories) bzw. „What is the capital of France“
(smollm2).

\* Die Dauer zählt ab dem Absenden, also **einschließlich der Verarbeitung
der Eingabe samt Chat-Vorlage**, gezählt werden aber nur die Tokens der
Antwort. Bei kurzen Antworten liegt die Rate deshalb weit unter dem reinen
Schreibtempo.

Was man daran sieht: int8 spart Platz, war hier aber nicht schneller als f32
(Ursache nicht untersucht). Und die Modelle sind klein: SmolLM2-135M antwortet
auf die Frage richtig, SmolLM2-360M in diesem Lauf mit einer Ausrede.

Nachmessen: [`tools/qtest/measure.py`](tools/qtest/measure.py), Zeitprotokoll in
[`docs/messungen/protokoll.txt`](docs/messungen/protokoll.txt).

## Grenzen

- **Nur in QEMU getestet**, nie auf echter Hardware. Auf Apple Silicon wird
  x86 vollständig emuliert (TCG); die Geschwindigkeiten sagen nichts über
  echte x86-Rechner aus.
- **Kein Betriebssystem im eigentlichen Sinn:** keine Prozesse, kein
  Scheduler, kein Userspace, kein Speicherschutz. Alles läuft in Ring 0.
- Die Shell läuft im Tastatur-Interrupt, das Zeichnen im Timer-Interrupt. Das
  ist einfach, aber nicht so, wie man es in einem echten Kernel macht.
- **Chat ohne Gedächtnis:** jede Eingabe beginnt ein neues Gespräch.
- Die Chat-Vorlage wird am Modellnamen erkannt. Für TinyLlama ist eine Vorlage
  eingebaut, aber nie mit einem Modell getestet worden.
- Das int8-Quantisieren der Zwischenwerte im Kernel schneidet Nachkommastellen
  ab; `runq.c` aus llama2.c rundet. Wie sehr das die Ausgaben verändert, ist
  nicht gemessen.
- Fehlerhafte Modelldateien werden kaum geprüft und können den Kernel zum
  Absturz bringen; dasselbe gilt für ein Modell, das nicht in den Heap passt.
- Disk nur per ATA-PIO mit Warteschleife (kein DMA, keine Interrupts).
- Dateisystem: 1 MiB, Namen bis 16 Zeichen, wird immer komplett neu
  geschrieben. Wird der Baum größer, wird **ohne Meldung** nicht mehr
  gespeichert.
- `llm info` zeigt Token-Zahl und Zeit der letzten Antwort auch nach einem
  Modellwechsel, also unter Umständen die des vorherigen Modells.
- US-Tastaturlayout; ausgegeben wird nur druckbares ASCII (keine Umlaute).
- Keine Unit-Tests, nur Skripte, die QEMU fernsteuern und Bildschirmfotos
  vergleichen.

## Herkunft: was nicht von hier stammt

**blog_os** von Philipp Oppermann ist der Ausgangspunkt
([Tutorial](https://os.phil-opp.com/)). Verglichen mit dessen Stand
`post-10` sind so viele Codezeilen hier wortgleich (Kommentare und sehr kurze
Zeilen nicht mitgezählt):

| Datei | wortgleich |
|---|---|
| `gdt.rs`, `memory.rs` | je 93 % |
| `vga_buffer.rs` | 79 % |
| `interrupts.rs` | 47 % |
| `allocator.rs` | 36 % |
| `main.rs` | 34 % |
| `desktop.rs`, `shell.rs`, `src/llm/*`, `llmdisk.rs` | höchstens 1 % |

Auch die Target-Datei und die Cargo-Konfiguration folgen dem Tutorial.

**llama2.c** von Andrej Karpathy ist die Vorlage für die Inferenz. `model.rs`
(f32-Pfad und Gewichtsreihenfolge), der SentencePiece-Tokenizer und der
Sampler sind Portierungen nach Rust; der Q8_0-Pfad folgt `runq.c`. Selbst
dazugekommen sind vor allem der Byte-BPE-Tokenizer für Hugging-Face-Modelle,
die Chat-Vorlagen, das Disk-Format und der schrittweise Ablauf in `job.rs`.

**Schrift:** font8x8 (Public Domain).

Lizenztexte: [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md). Für den
eigenen Anteil ist noch **keine Lizenz** festgelegt.

## KI-Einsatz

Den Code, die Host-Skripte und dieses README hat zum größten Teil
**Claude** (Anthropic, über Claude Code) geschrieben, die Fehlersuche
eingeschlossen. Ich war beim Start neu in Rust und Kernel-Entwicklung.

Mein Anteil: die Idee, die Richtung (welche Funktion als Nächstes), die Wünsche
an die Oberfläche und Ausprobieren in QEMU. Nicht alles habe ich selbst
ausprobiert; ein Teil der Funktionen wurde nur automatisiert im unsichtbaren
QEMU geprüft.

Die Git-Historie beginnt mit einem einzigen Import-Commit. Wer wann welche
Zeile geschrieben hat, lässt sich daraus nicht ablesen. Kommentare im Code
verweisen teils auf nummerierte „gotchas“: das sind private
Entwicklungsnotizen, die nicht Teil des Repositorys sind.
