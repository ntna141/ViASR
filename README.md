# ViASR

On-device Vietnamese and English transcription for iOS 18 and macOS 15. Requires Swift 6.2. The library has no external runtime dependencies.

The default model shares one set of encoder weights across offline transcription and both dictation modes. Each time the engine recognizes audio, it uses 128 positions for up to 1,024 mel frames (about 10.24 seconds) and 448 positions for longer inputs. This includes the last window of a long recording.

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

Files use AVAudioFile. ViASR mixes channels and resamples audio to 16 kHz. Offline transcription keeps pauses within each window for context. When more than 35 seconds remain, ViASR uses Silero VAD to find a split between 30 and 35 seconds. It chooses the point with the most room on both sides inside a pause. If speech continues, it uses the frame with the lowest speech probability.

While the engine recognizes one window, ViASR reads, resamples and checks the next window for speech. It prepares at most one window ahead per recording. Silero processes audio in order and keeps its state across window boundaries. Short recordings use one window and run directly.

ViASR skips recognition only when every frame in a window scores below 0.1. It keeps the entire window if any frame reaches that threshold. For the last window, including a short recording, voice detection stops as soon as a frame qualifies. Segment ranges use the original recording timeline, including skipped time. They mark input windows and do not identify individual words. Cancel the calling task to stop between processing steps.

## Dictation

The app supplies audio and manages capture, permissions and input levels. Send mono Float samples at one sample rate. Await each `append` before you send the next buffer.

```swift
let asr = Transcriber()
let session = asr.dictation()
for try await samples in buffers {
    try await session.append(samples, sampleRate: 48_000)
}
let transcript = try await session.finish()
print(transcript.text)
```

The default mode is `.finalOnly`. The default pause is 6 seconds, keeping multi-sentence context across natural pauses to match offline accuracy, and trimming excess trailing silence past 384 ms before recognition. Use `asr.dictation(onPause: .milliseconds(700))` for earlier commits. For continuous speech, ViASR splits at the midpoint of the widest pause between 30 and 35 seconds (or the frame with the lowest speech probability if speech does not pause), matching offline transcription.

Both dictation modes use the same encoder and final decoder. A change in encoder width does not split a phrase or commit a preview.

Silero continues detecting speech while the engine recognizes a phrase. Each session can queue one more completed phrase. If a third phrase ends before the first finishes, `append` waits for space. An append can return before recognition completes.

To display completed phrases as they arrive, read `session.segments` in a separate task. The stream emits final segments in order. A final recognition error closes the stream even if no more audio arrives.

Call `finish()` to decode the last phrase without waiting for a pause. It waits for all pending phrases and returns the complete transcript. Call `await session.cancel()` to discard pending audio.

### Revisable previews

Use `.interim` to display the current phrase while the speaker talks. Read `events` in a separate task while the app sends audio.

```swift
let session = Transcriber.shared.dictation(mode: .interim)
let display = Task {
    var committed = [String]()
    var preview = ""
    for try await event in session.events {
        switch event {
        case .interim(let segment):
            preview = segment.text
        case .final(let segment):
            committed.append(segment.text)
            preview = ""
        }
        print((committed + [preview]).joined(separator: " "))
    }
}
for try await samples in buffers {
    try await session.append(samples, sampleRate: 48_000)
}
let transcript = try await session.finish()
try await display.value
```

Each preview replaces the whole active phrase. An empty preview clears it. A final event commits the phrase permanently. Both `session.segments` and `finish()` include only final segments. Use one reader per stream.

ViASR first attempts a streaming preview after 500 ms of continuous phrase audio, waiting at least 300 ms of additional audio (or twice the previous preview time) between streaming attempts. When speech pauses for 384 ms, it runs one provisional preview — even for phrases shorter than 500 ms — and stays idle while silence continues. If speech resumes before the commit pause, the active phrase extends and revises. Every preview stays within the fast 10.24-second (`128`-position) encoder window: once an active phrase grows past 10.24 seconds, ViASR freezes the preview prefix (preferring the latest pause boundary) and previews only the recent tail so live updates stay fast. A slow reader gets the latest preview and all final segments in order.

The decoder uses the previous preview's token IDs as guesses while previewing the same tail, and hands them off to final recognition when the phrase fits within 10.24 seconds. It encodes the current audio again and verifies the guesses in batches. At the first mismatch it discards the remaining guesses and continues one token at a time. If the top token scores tie, ViASR retries without a draft. Models that output only one position use ordinary greedy decoding.

For phrases up to 10.24 seconds, if the final trimmed audio matches the latest completed or in-flight preview (such as after a pause commit or a post-pause `finish()`), ViASR commits that result directly without re-running the engine. For longer phrases where previews rolled onto a tail window, ViASR discards the fast interim chunks at commit time and runs one full-context decode over the whole phrase to match offline accuracy. A failed preview does not stop final recognition. Short phrases can still go straight to a final result when `onPause` is shorter than 384 ms.

## Mac dictation CLI

Run one command from the ViASR directory. The first command prints final phrases. The second also shows a live preview.

```sh
swift run -c release viasr-dictate
swift run -c release viasr-dictate --mode interim
```

Allow microphone access for your terminal when macOS asks. The first run downloads the model and prepares it for your Mac. Wait for `Listening` before you speak. Press Return or Ctrl+C to stop and finish the last phrase.

The CLI uses the default input device. It saves the mono samples sent to ViASR at the input sample rate in a new WAV file under `Recordings/`. Git ignores this directory. Use `--no-save` to skip the file or `--output take.wav` to choose a new file. The CLI refuses to overwrite an existing file.

To compare both modes with the same audio, record once and replay the file at its original speed.

```sh
swift run -c release viasr-dictate --mode interim --output take.wav
swift run -c release viasr-dictate --mode finalOnly --input take.wav
```

Replay uses no microphone and saves no copy unless you specify `--output`. Use `--model DIRECTORY` for a local model or `--pause-ms 500` to change the pause. Final phrases go to standard output. Status messages and previews go to standard error.

## Voice detection

Both modes run [Silero VAD v6.3](https://github.com/snakers4/silero-vad/releases/tag/v6.3) on the CPU with Accelerate. Silero processes 512 samples at 16 kHz per frame. Both modes treat scores below 0.35 as a pause. Dictation starts a phrase at a probability of 0.5 and retains up to 200 ms of preceding audio. The dictation pause duration rounds up to a whole 32 ms frame (6,016 ms by default), and trailing silence past 384 ms is trimmed before recognition.

The package includes the original [16 kHz weights](https://github.com/snakers4/silero-vad/blob/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad_16k.safetensors) and [MIT license](Sources/ViASR2B/Silero-LICENSE.txt). The first use loads 1.24 MB of weights. Each offline request and dictation session has its own recurrent state and shares the weights.

## Model selection and lifecycle

The one-line API uses `Transcriber.shared`. The first transcription downloads missing files and opens the engine. For control over model selection and memory, create a transcriber. Construction does no file or network I/O.

```swift
let asr = Transcriber(model: .viASR2B, inference: .ane)
try await asr.load()
let first = try await asr.transcribe(fileURL)
await asr.unload()
let next = try await asr.transcribe(nextURL)
```

`load()` is optional. Use it to prewarm before the first request. `try await Transcriber.load()` returns a prewarmed instance. The default `.automatic` selects `.ane`, which allows Core ML to use the Neural Engine and CPU. Select `.cpu` for CPU-only execution. Read `asr.model` and `asr.inference` for the resolved selection.

`await asr.unload()` releases this instance's engine reference. The next request reloads it. Active work can finish. Copies of an instance share its state. Separate instances can share the same engine until the last user releases it. `await asr.isLoaded` reports whether this instance holds it.

ViASR releases the engine after 60 idle seconds by default. Set `idleUnload: nil` to disable the timer. Memory pressure still releases idle engines. Active engines can finish their work first. Files stay on disk.

## Installation

```swift
try await Transcriber.download()
let installed = try await Transcriber.isInstalled()
let cached = try await Transcriber.loadIfInstalled()
let local = try await Transcriber.load(from: aneDirectory)
```

`download()` saves about 699 MB from the [pinned revision](https://huggingface.co/nl1cs/vi-asr-2b/tree/13717686b2e191c86da3ed1378c9aec3910bf46d/ane) in Application Support. The package supplies the encoder graphs. Both widths share the same downloaded weights. ViASR checks the file digests during installation. Core ML specialization starts on load. `isInstalled()` checks the marker and file sizes. Both backends share these files. Concurrent callers share the transfer. Cancelling the last caller stops it. Retries reuse verified files.

`loadIfInstalled()` returns nil for an incomplete installation. If files are missing during a later reload, it throws `TranscriberError.notInstalled`. `load(from:)` verifies and reopens the same local folder. Both paths stay offline after eviction.

Use `load(from:)` to select the original fixed 448 model or the [experimental 160/448 encoder](Tools/Encoder/README.md). The experimental encoder uses its shorter window for up to 1,280 mel frames (about 12.8 seconds).

Use the [offline decoder experiment](Tools/Decoder/README.md) to compare a single-token decoder with the default model.

## Scope

ViASR routes model selection and owns audio input and public results. ViASRInference defines the provider and mode interfaces.

In ViASR2B, the offline policy resamples audio, selects windows and assigns segment times. The engine owns feature extraction, Core ML models and greedy decoding. It processes one window at a time so concurrent requests can share the same inference buffers. Core ML can use the CPU and Neural Engine. The actual placement depends on the device.

Offline transcription and dictation share one engine per installed backend. Each dictation session keeps its own audio buffer and holds the engine until it finishes or is cancelled.
