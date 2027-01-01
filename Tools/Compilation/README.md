# Core ML load benchmark

Run these commands from the ViASR package on an Apple silicon Mac. Use the installed fixed model and the Gemmbeddings audio fixtures. The flexible bundle is optional. See the [encoder export instructions](../Encoder/README.md).

```sh
model="$HOME/Library/Application Support/ViASR/13717686b2e191c86da3ed1378c9aec3910bf46d"
audio="$PWD/../Gemmbeddings/Tests/GemmbeddingsTests/Fixtures/audio"
flex="$HOME/Library/Application Support/ViASR/Experiments/Encoder160"
work=$(mktemp -d)
python3 Tools/Compilation/run.py "$model" "$audio" "$work/load" --variant "$flex" --jobs 1 2
```

## Compare encoder partitions

The exporter uses the pinned 48 layers and their packed weights. It cuts the graph at residual outputs and copies the constants each block needs. The 8-layer export controls for re-exporting the original partition. These partial bundles are for the benchmark only. Keep them separate from the installation.

```sh
for n in 4 8 16
do
    uv run --python 3.12 --with coremltools==9.0 --with numpy python Tools/Compilation/partition.py "$model" "$work/layers$n" --layers "$n"
done
python3 Tools/Compilation/run.py "$model" "$audio" "$work/partitions" --variant "$work/layers4" --variant "$work/layers8" --variant "$work/layers16" --jobs 1
```

## Read the results

Each case gets a new model directory and a separate test process per pass. The runner writes one first load and three repeat loads by default. It compares the transcripts for the fixture and four concatenated copies. It deletes its temporary model copies after each case. The JSON reports remain in the output directory.

- `first_ms` measures elapsed time to open the front end, encoder blocks and decoder on a fresh path with CPU and Neural Engine enabled. This includes Core ML specialization when the system has no cache entry. It excludes export, download, copying, verification, buffer setup and prediction.
- `cached_ms` gives the median time to open the same files in new processes. The runner flags similar first and repeat times with `distinct_load_times: false`. Timing alone cannot prove cache status.
- `peak_load_mib` and `peak_process_mib` measure the first test process through loading and through prediction. They exclude the separate system compiler service.
- `encoder_ms` lists the first and second predictions for short audio, then the first and second for longer audio. The flexible model switches shapes between the two pairs.
- `model_ms` in each raw report includes time spent waiting inside each model load. Concurrent loads overlap. Use elapsed time to compare cases.

Run one benchmark at a time. Repeat first-load measurements on new paths before interpreting small differences.

## Compare installation times

Use the fixed model and audio paths above. This test copies real files to fresh temporary directories. It delays each of the eight weight files by 1.5 seconds to simulate a total of 12 seconds of transfer time. It makes no network requests. The test reports transfer and verification, first load and repeat load separately. The repeat load opens another engine in the same process.

```sh
VIASR_INSTALL=1 VIASR_MODEL="$model" VIASR_AUDIO="$audio" VIASR_DELAY_MS=1500 swift test -c release --filter offlineInstallation
```

## Compare weight formats

Use the model and audio paths above. Export only the first eight encoder layers. Keep the exports outside the installation. Run each command separately.

```sh
uv run --python 3.12 --with coremltools==9.0 --with numpy python Tools/Compilation/weights.py "$model" "$work/exports"
uv run --python 3.12 --with numpy python Tools/Compilation/measure_weights.py "$model" "$audio" "$work/exports" "$work/ane"
uv run --python 3.12 --with numpy python Tools/Compilation/measure_weights.py "$model" "$audio" "$work/exports" "$work/cpu" --cpu --rounds 1
```

Add `--clips directory` to include more 16 kHz mono WAV files up to 35 seconds long. Each run includes `weather.wav`. The first round compares valid output frames with the installed block. The mixed export checks the export process. The aligned export widens 3-bit indices to 4 bits and 6-bit indices to 8 bits. It keeps the original values, as do the 8-bit and FP16 exports. The 4-bit export reduces one 6-bit table to 16 entries.

Read `summary.json` for median times across fresh directories and repeat loads in separate processes. Time includes opening the block and any Core ML specialization. The test loads the front end separately. Prediction times use the same weather clip. Memory covers the test process only. The compute plan reports preferred devices. The CPU run checks execution without the Neural Engine.

`relative_l2` is the norm of the output difference divided by the norm of the installed block output across all clips. It does not measure word error rate. Mac timings do not predict iPhone performance.

## Measure startup after installation

Use the installed model and audio paths above. Run this test only after the default model has completed installation. The test calls the public `Transcriber.load()` method. That method can download missing files. Keep the model at the same location for every run.

```sh
for n in 1 2 3 4 5 6 7
do
    VIASR_STARTUP="$work/startup-$n.json" VIASR_AUDIO="$audio" swift test -c release --filter cachedStartup
done
```

Each process measures the time from the start of `load()` to the ready transcriber and to the first transcript of `weather.wav`. The test checks the text and confirms that both default load methods reuse the engine. `reuse_ms` measures a second `load()` with the first transcriber still alive. The memory fields report the peak footprint of the test process at each stage.
