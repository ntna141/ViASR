# Offline encoder

The flexible encoder has one set of weights. Each of the seven Core ML models supports two input shapes. ViASR uses 160 positions for up to 1,280 mel frames (about 12.8 seconds) and 448 positions for longer windows. It keeps the 35-second window and the existing quiet boundary search.

The front end and six encoder blocks alternate between two output buffers. Each width has its own buffers. For short audio, ViASR pads the final keys and values to the width that the decoder expects. The existing attention mask excludes the padding.

Use the flexible model for workloads with many short clips. On the M5, switching shapes took about 40 ms. Test first load time, peak memory and sustained performance on each target phone before deployment.

## Export

Run these commands from the package directory. The tool uses the installed model as input and leaves the original files in place. The destination must be new. The manifest pins the generated files to Xcode 27.2 (27B52). A different compiler can produce different files.

```sh
export VIASR_MODEL="$HOME/Library/Application Support/ViASR/13717686b2e191c86da3ed1378c9aec3910bf46d"
export VIASR_ENCODER="$HOME/Library/Application Support/ViASR/Experiments/Encoder160"
uv run --python 3.12 --with coremltools==9.0 --with numpy python Tools/Encoder/export.py "$VIASR_MODEL" .build/encoder/export --bundle "$VIASR_ENCODER"
```

The bundle is about 699 MB. It includes the original decoder. Only the front end and encoder graphs change. Each runtime file must match its SHA-256 digest.

```swift
let directory = URL.applicationSupportDirectory.appending(path: "ViASR/Experiments/Encoder160")
let asr = try await Transcriber.load(from: directory)
```

## Verify

Set `VIASR_AUDIO` to the directory with the Gemmbeddings audio fixtures. The test compares text and segment ranges across the width boundary, at 35 seconds and after a switch back to short audio.

```sh
export VIASR_AUDIO="$PWD/../Gemmbeddings/Tests/GemmbeddingsTests/Fixtures/audio"
swift test -c release --filter encoderWindowParity
VIASR_MODEL="$VIASR_ENCODER" swift test -c release --filter offlineReference
```

To measure both bundles, set `VIASR_CLIPS` to a directory of WAV recordings. Run each model in a separate process. Compare transcript lines. The last line shows verified load time, the first transcription and the total time for all clips after warmup. Keep uncached loads separate.

```sh
swiftc -O -parse-as-library -swift-version 6 -I .build/release Tools/Decoder/Measure.swift .build/release/libViASR.a -o .build/release/measure
/usr/bin/time -l .build/release/measure "$VIASR_MODEL" "$VIASR_CLIPS"/*.wav
/usr/bin/time -l .build/release/measure "$VIASR_ENCODER" "$VIASR_CLIPS"/*.wav
```
