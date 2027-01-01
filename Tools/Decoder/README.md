# Offline decoder experiment

The installed decoder uses eight positions for every call. The test bundle uses eight positions for the six prompt tokens. It sends only the last prompt position to the vocabulary projection. Each later call uses one position. Both functions read the same packed weights and use the same attention cache.

Run these commands from the ViASR package directory. Use the original local model as input. The exporter checks its graph and weights against the package manifest. The compiled files are pinned to the output from Xcode 27.2 (27B52). A different compiler can change the files and cause verification to fail.

```sh
export VIASR_MODEL="$HOME/Library/Application Support/ViASR/13717686b2e191c86da3ed1378c9aec3910bf46d"
export VIASR_DECODERS="$PWD/.build/decoder"
candidate="$HOME/Library/Application Support/ViASR/Experiments/Decoder1"
uv run --python 3.12 --with coremltools==9.0 --with numpy python Tools/Decoder/export.py "$VIASR_MODEL/dec.mlmodelc" "$VIASR_DECODERS" --split --widths 1 --bundle "$candidate"
```

Use a new destination. The command writes a separate 699 MB bundle. The normal download and cache stay unchanged.

```swift
let directory = URL.applicationSupportDirectory.appending(path: "ViASR/Experiments/Decoder1")
let asr = try await Transcriber.load(from: directory)
```

## Compare widths

Set `VIASR_CLIPS` to a directory of mono 16 kHz WAV files, each 20 ms to 35 s long. The first command exports a width-8 control. The second exports the four split decoders. The test keeps all variants in memory, encodes each recording once, rotates the decode order and checks the transcripts against the original. It excludes the warmup from the totals.

```sh
uv run --python 3.12 --with coremltools==9.0 --with numpy python Tools/Decoder/export.py "$VIASR_MODEL/dec.mlmodelc" "$VIASR_DECODERS"
uv run --python 3.12 --with coremltools==9.0 --with numpy python Tools/Decoder/export.py "$VIASR_MODEL/dec.mlmodelc" "$VIASR_DECODERS" --split
swift test -c release --filter decoderWidths
```

## Verify interim previews

Set `VIASR_MODEL` to the installed model directory and `VIASR_CLIPS` to a directory of mono 16 kHz WAV files. Run the benchmark on the installed eight-position decoder.

```sh
swift test -c release --no-parallel --filter speculativePreviewBenchmark
```

The benchmark starts each recording with an empty draft. It uses the first 1.024 seconds, then adds 512 ms per preview up to 6.144 seconds. It encodes each input once and alternates which decoder runs first. Both runs use the same model. The speculative run takes its draft from its own previous prediction.

Compare decoder time, prediction calls and token differences. The stable prefix count measures how many leading draft tokens match the new greedy prediction, summed over all previews. Encoding time includes feature extraction. The benchmark excludes warmup, voice detection and scheduling. The fixed intervals make the decoder comparison repeatable. Live sessions adapt the interval to the time each preview takes.

## Measure one bundle at a time

Use the release library from the test above. Run each model in a separate process. Compare the transcript lines and the peak memory footprint. The last line gives the verified load time, first transcription time and total time for all files after warmup. Record first loads separately from cached loads.

```sh
swiftc -O -parse-as-library -swift-version 6 -I .build/release Tools/Decoder/Measure.swift .build/release/libViASR.a -o .build/release/measure
/usr/bin/time -l .build/release/measure "$VIASR_MODEL" "$VIASR_CLIPS"/*.wav
/usr/bin/time -l .build/release/measure "$candidate" "$VIASR_CLIPS"/*.wav
```
