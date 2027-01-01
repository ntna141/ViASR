# ViASR

On-device Vietnamese and English transcription for iOS 18 and macOS 15. Requires Swift 6.2. The library has no external runtime dependencies.

## Offline

Add the local Swift package and link the ViASR product.

```swift
import ViASR

let transcript = try await Transcriber.transcribe(fileURL)
print(transcript.text)

for segment in transcript.segments {
    print(segment.range, segment.text)
}
```

For mono Float samples, supply the source sample rate.

```swift
let transcript = try await Transcriber.transcribe(samples, sampleRate: 48_000)
```

Files use AVAudioFile. ViASR mixes channels and resamples audio to 16 kHz. For recordings longer than 35 seconds, it searches the last five seconds of each window for a quiet boundary. Segment ranges mark input windows. They do not identify individual words. Cancel the calling task to stop between processing steps.

## Model selection and lifecycle

The one-line API uses `Transcriber.shared`. The first transcription downloads missing files and opens the engine. For control over model selection and memory, create a transcriber. Construction does no file or network I/O.

```swift
let asr = Transcriber(model: .viASR2B, inference: .ane)
try await asr.load()
let first = try await asr.transcribe(fileURL)
asr.unload()
let next = try await asr.transcribe(nextURL)
```

`load()` is optional. Use it to prewarm before the first request. `try await Transcriber.load()` returns a prewarmed instance. The default `.automatic` selects `.ane`, which allows Core ML to use the Neural Engine and CPU. Select `.cpu` for CPU-only execution. Read `asr.model` and `asr.inference` for the resolved selection.

`unload()` releases this instance's engine reference. The next request reloads it. Active work can finish. Copies of an instance share its state. Separate instances can share the same engine until the last user releases it. `isLoaded` reports whether this instance holds it.

ViASR releases the engine after 60 idle seconds by default. Set `idleUnload: nil` to disable the timer. Memory pressure still releases idle engines. Active engines can finish their work first. Files stay on disk.

## Installation

```swift
try await Transcriber.download()
let installed = try await Transcriber.isInstalled()
let cached = try await Transcriber.loadIfInstalled()
let local = try await Transcriber.load(from: aneDirectory)
```

`download()` saves about 699 MB from the [pinned revision](https://huggingface.co/nl1cs/vi-asr-2b/tree/13717686b2e191c86da3ed1378c9aec3910bf46d/ane) in Application Support. It checks file digests. Core ML specialization starts on load. `isInstalled()` checks the marker and file sizes. Both backends share these files. Concurrent callers share the transfer. Cancelling the last caller stops it. Retries reuse verified files.

`loadIfInstalled()` returns nil for an incomplete installation. If files are missing during a later reload, it throws `TranscriberError.notInstalled`. `load(from:)` verifies and reopens the same local folder. Both paths stay offline after eviction.

The [flexible offline encoder](Tools/Encoder/README.md) uses a shorter graph for clips up to about 12.8 seconds. Load this separate bundle with `load(from:)`. The default download keeps the fixed encoder. Both versions reuse the encoder output buffers.

Use the [offline decoder experiment](Tools/Decoder/README.md) to compare a single-token decoder with the default model.

## Scope

ViASR routes model selection and owns audio input and public results. ViASRInference defines the provider and mode interfaces.

In ViASR2B, the offline policy resamples audio, selects windows and assigns segment times. The engine owns feature extraction, Core ML models and greedy decoding. It processes one window at a time so concurrent requests can share the same inference buffers. Core ML can use the CPU and Neural Engine. The actual placement depends on the device.

Dictation is pending. Recording and live decoding report `AudioError.dictationUnavailable`.
