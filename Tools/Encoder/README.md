# Encoder

The default encoder shares one set of weights across seven Core ML graphs. Offline transcription and both dictation modes use 128 positions through 1,024 mel frames and 448 positions above that limit. The encoder checks the input against the shorter mel buffer for each request. The audio policy sets the boundaries before the encoder selects a width.

## Offline benchmark on Apple M5

We used the same 128/448 package with two release versions of the library. The previous version always chose 448 for offline audio. The shared encoder selected the smallest window that fit. Each process transcribed one file to warm the model, then called `transcribe(fileURL)` for each of the 32 English and Vietnamese FLEURS files in filename order. Times include file input, Silero and decoding. They exclude model loading and warmup.

| Measurement | Previous offline | Shared encoder |
| --- | ---: | ---: |
| All 32 recordings, mean total over two runs | 9.99 s | 6.57 s |
| 22 short recordings, mean per file | 295 ms | 128 ms |
| 10 longer recordings, mean per file | 350 ms | 376 ms |
| Highest process footprint over the two warm runs | 59.7 MiB | 62.8 MiB |

All 32 transcripts and segment ranges matched the previous version and the separate fixed 448 reference. Five longer files immediately followed a short file. These took an extra 52 ms on average. The remaining five longer files averaged less than 1 ms of extra time.

To isolate the switch cost, we repeated `vi_vn01.wav` twice (10.2 seconds) and `vi_vn05.wav` twice (10.56 seconds) in one process for ten cycles. We excluded the first cycle and compared the first and second calls for each file. The median extra time was 49 ms going to 128 and 55 ms going to 448.

## Profile each Core ML graph

Set `VIASR_MODEL` to the fixed 448 reference directory, `VIASR_ENCODER` to the installed 128/448 model directory and `VIASR_CLIPS` to the folder containing the two 16 kHz mono recordings above.

```sh
sh Tools/Encoder/measure.sh .build/graph-profile profile
python3 Tools/Encoder/profile_shapes.py .build/graph-profile/profile.tsv
```

The first command runs the benchmark and prints the summary. The second reads the saved timings. The profiler computes the mel features once per recording and checks each transcript against its initial decode. It uses the same encoder, buffers and decoder as the library. Only the benchmark supplies timers around the seven synchronous Core ML prediction calls.

Each cycle runs the short clip three times, then the long clip three times. We discard the first cycle. For each of the next 24 cycles, `extra` measures the first call minus the second. The control measures the second minus the third. The report takes the median of each set of paired differences. The `other` row includes buffer preparation, feature providers, output validation and padding. Timings exclude file loading, feature extraction and voice detection.

### Apple M5 shape changes

| Median extra time | 448 to 128 | 128 to 448 |
| --- | ---: | ---: |
| Front end | 9.07 ms | 9.34 ms |
| enc_00 | 6.70 ms | 7.07 ms |
| enc_08 | 5.93 ms | 6.44 ms |
| enc_16 | 6.13 ms | 6.59 ms |
| enc_24 | 6.10 ms | 6.62 ms |
| enc_32 | 6.18 ms | 6.56 ms |
| enc_40 | 7.50 ms | 8.02 ms |
| Six blocks together | 38.68 ms | 41.26 ms |
| Encoder outside prediction calls | 0.07 ms | 0.02 ms |
| Full encoder | 47.70 ms | 50.83 ms |
| Decoder | 2.58 ms | 1.96 ms |
| Encoder and decoder | 50.18 ms | 52.85 ms |

The table uses a separate median for each subtotal. The control difference for the full encoder was 0.14 ms going to 128 and −0.02 ms going to 448. Both transcripts matched the fixed 448 reference on all measured passes. The timers measure elapsed time in Core ML calls. They cannot separate framework work from hardware execution or predict how much a graph merge will save.

## Compare merged encoder graphs

Use the original pinned 448 directory for `VIASR_MODEL`. Set `VIASR_CLIPS` to the 32 mono 16 kHz WAV files used for the benchmarks. Include `vi_vn01.wav` and `vi_vn05.wav` for the switch test. Use a fresh output directory for each first-load comparison.

```sh
out=.build/merged-encoder
for n in 8 16 48; do
    uv run --python 3.12 --with coremltools==9.0 --with numpy python Tools/Encoder/merge.py "$VIASR_MODEL" "$out/$n" --layers "$n"
done
sh Tools/Encoder/measure.sh "$out" merge 16 48
```

The exporter connects the residual output of one block to the next block and removes the intermediate identity. It retains the packed weights in separate files with their original offsets. The front end stays separate. Only the benchmark loads these layouts. The library still uses six encoder blocks.

The tool checks the merged layouts against the 8-layer baseline. Each process loads the graphs serially with CPU and Neural Engine enabled. The first process opens a fresh path. The cached load is the median of the next four processes. These times include setting up the encoder, decoder and buffers. The library loads models concurrently, so these timings apply to the benchmark. Peak resident size and process footprint come from `/usr/bin/time -l` and exclude the system compiler process.

The profile uses 24 paired switches in each direction. The final-only pass uses Silero segmentation. The offline pass measures feature extraction, encoding and decoding for each complete recording up to 35 seconds. It excludes file input and voice detection. The preview pass uses the previous preview as a draft. All three exclude loading and warmup. Run `python3 Tools/Encoder/compare_layouts.py "$out" 16` to check saved transcripts, segment times and memory again.

### Merged graph results on Apple M5

| Measurement | 6 × 8 layers | 3 × 16 layers | 1 × 48 layers |
| --- | ---: | ---: | ---: |
| Switch to 128, median extra ms | 46.9 | 44.4 | 39.6 |
| Switch to 448, median extra ms | 50.5 | 47.3 | 39.8 |
| Repeat 128, median ms | 44.2 | 43.7 | 43.3 |
| Repeat 448, median ms | 221.5 | 220.8 | 221.4 |
| First serial load, s | 53.35 | 54.90 | 59.36 |
| Cached serial load, median ms | 362 | 350 | 345 |
| First process peak resident size, MiB | 171.9 | 294.2 | 777.8 |
| First process peak footprint, MiB | 85.7 | 65.4 | 181.7 |
| Highest cached process resident size, MiB | 79.9 | 88.7 | 125.7 |
| Highest cached process footprint, MiB | 67.3 | 55.2 | 72.0 |
| Final-only, mean of two totals in s | 6.630 | 6.573 | 6.683 |
| Whole-clip inference, total s | 6.675 | 6.379 | 6.463 |
| Preview, mean ms | 59.68 | 59.07 | 61.12 |

All three layouts matched the fixed 448 reference on 32 whole clips, 46 final segments including time ranges and 341 previews. The packed encoder weights matched byte for byte. Each layout had one first load on a fresh path. First-load times and small differences in throughput need more runs before drawing conclusions.

The single merged block still took about 30 ms extra to switch. The front end added about 10 ms. The 16-layer layout had three switches to 128 above 60 ms, which raised the mean to 48.8 ms. The 8-layer layout had a mean of 47.0 ms in that direction. Larger blocks increased peak resident memory, especially on the first run. These measurements do not establish memory use on iPhone.

## Optional 160/448 experiment

The flexible encoder has one set of weights. Each of the seven Core ML models supports two input shapes. ViASR uses 160 positions for up to 1,280 mel frames (about 12.8 seconds) and 448 positions for longer windows. Both encoder variants use the same 35-second limit and Silero VAD for offline segmentation.

The front end and six encoder blocks alternate between two output buffers. Each width has its own buffers. For short audio, ViASR pads the final keys and values to the width that the decoder expects. The existing attention mask excludes the padding.

On the M5, switching between 160 and 448 positions took about 40 ms. Test first load time, peak memory and sustained performance on each target phone before deployment.

## Export

Run these commands from the package directory. The tool uses the original fixed 448 model from the pinned revision as input and leaves the original files in place. The destination must be new. The manifest pins the generated files to Xcode 27.2 (27B52). A different compiler can produce different files.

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

Set `VIASR_MODEL` to the fixed 448 reference and `VIASR_ENCODER` to the installed 128/448 directory or the experimental 160/448 bundle. The boundary test compares text and time ranges at both thresholds, after a switch back to short audio and across multiple windows. Set `VIASR_CLIPS` to a directory of WAV files for the clip comparison.

```sh
export VIASR_AUDIO="$PWD/../Gemmbeddings/Tests/GemmbeddingsTests/Fixtures/audio"
swift test -c release --no-parallel --filter 'encoderWindowParity|offlineEncoderClipParity'
VIASR_MODEL="$VIASR_ENCODER" swift test -c release --filter offlineReference
```

To measure both bundles, set `VIASR_CLIPS` to a directory of WAV recordings. Run each model in a separate process. Compare transcript lines. The last line shows verified load time, the first transcription and the total time for all clips after warmup. Keep uncached loads separate.

```sh
swiftc -O -parse-as-library -swift-version 6 -I .build/release Tools/Decoder/Measure.swift .build/release/libViASR.a -o .build/release/measure
/usr/bin/time -l .build/release/measure "$VIASR_MODEL" "$VIASR_CLIPS"/*.wav
/usr/bin/time -l .build/release/measure "$VIASR_ENCODER" "$VIASR_CLIPS"/*.wav
```

## Fixed encoder benchmark

Set `VIASR_MODEL` to the original fixed 448 model directory and `VIASR_CLIPS` to a folder of mono 16 kHz WAV files. Use a separate output directory for each width. The exports reuse the original weights and the installed decoder. They are benchmark inputs only.

```sh
out=.build/fixed-encoder
for width in 128 160; do
    uv run --python 3.12 --with coremltools==9.0 --with numpy python Tools/Encoder/export.py "$VIASR_MODEL" "$out/$width" --fixed "$width"
done
sh Tools/Encoder/measure.sh "$out"
python3 Tools/Encoder/score.py "$out" "$out/refs.json"
```

Supply a UTF-8 JSON object in `refs.json` that maps each WAV filename to its reference transcript. The scorer uses Unicode NFC, case folding and alphanumeric words. It counts Vietnamese syllables separated by spaces as individual words.

Each process loads one encoder. The preview pass starts with 1.024 seconds of audio and adds 512 ms per step up to 6.144 seconds. It measures feature extraction, encoding and speculative decoding without waiting for live input. It reports encoder time separately.

The final pass applies Silero with the default 700 ms pause. At the 10.24 or 12.8 second limit, the benchmark splits at the lowest speech probability in the last fifth of the window. The original encoder uses its 30 to 35 second search range. The benchmark runs the final pass again in reverse order to check repeatability and warm memory use. The process footprint includes the decoder and audio buffers.

### Apple M5 results

The first 16 validation recordings from each [FLEURS](https://huggingface.co/datasets/google/fleurs) subset, `en_us` and `vi_vn`, produced 341 preview inputs and 783 reference words. All widths produced identical previews. Both final runs produced identical results for each width.

| Width | Mean encoder | Mean preview | Preview peak | Forced splits | Final word errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 48.2 ms | 65.3 ms | 60.0 MiB | 5 | 35 |
| 160 | 83.5 ms | 100.0 ms | 62.8 MiB | 2 | 32 |
| 448 | 224.1 ms | 239.8 ms | 62.2 MiB | 0 | 31 |

Only recordings with forced splits had different final text. These measurements exclude initial specialization and use one encoder per process.

## Revision across encoder windows

Use the same model, clips and reference file as the fixed benchmark. Run each candidate in a separate process. Silero keeps the original pause detection and 35 second limit.

```sh
out=.build/fixed-encoder/overlap
uv run --python 3.12 --with coremltools==9.0 --with numpy python Tools/Encoder/export.py "$VIASR_MODEL" "$out/128" --fixed 128
uv run --python 3.12 --with coremltools==9.0 --with numpy python Tools/Encoder/export.py "$VIASR_MODEL" "$out/flex" --short 128
sh Tools/Encoder/measure.sh "$out" overlap
python3 Tools/Encoder/score.py "$out" .build/fixed-encoder/refs.json --require flex-revision
```

The fixed 128 runs reuse 1, 2 or 3 seconds of audio at each cut. They align the previous suffix with the next prefix and revise around the middle matching word. Only the complete phrase becomes final. To require exact agreement for one of these runs, pass `--require 128-overlap-1`, `128-overlap-2` or `128-overlap-3`. A difference in any final segment, time range or unresolved join fails the check.

The flexible run loads one set of encoder weights. When a phrase exceeds 10.24 seconds, it first decodes a provisional 128 window, then decodes the whole phrase at 448. Timings include these provisional passes and exclude loading and warmup. In the library, only interim mode requests previews. Final-only mode selects the width once per completed phrase.

## Package and verify the default encoder

Use the flexible export from the previous step. The packaging tool checks the input shapes and original weight digests. It writes the compressed graph files to `Sources/ViASR2B/Encoder128.deflate` and updates `Assets.json`. The archive contains no weight files.

```sh
python3 Tools/Encoder/package.py "$out/flex"
VIASR_INSTALL=1 swift test -c release --no-parallel --filter revisableEncoderMatchesFullDictation
```

The test uses `VIASR_MODEL` as the fixed 448 reference and download source. It creates a temporary installation and compares both dictation modes with the reference on every WAV file in `VIASR_CLIPS`. Include at least one phrase longer than 10.24 seconds.

On the same 32 recordings, the 448 baseline had 31 word errors. The 1, 2 and 3 second overlaps had 32, 33 and 33 errors. They changed the final text of 2, 3 and 2 recordings respectively. The flexible run matched all 46 baseline segments and time ranges, including the five phrases that exceeded 10.24 seconds. Chunked dictation also matched the baseline on all 32 recordings.
