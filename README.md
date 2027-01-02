# ViASR

[abstractions.sh](https://abstractions.sh) · [Hugging Face](https://huggingface.co/nl1cs/vi-asr-2b)

Transcribe Vietnamese and English on device, even when speakers switch languages. Requires Swift 6.2 and iOS 18+ or macOS 15+.

ViASR currently supports only the [Vi-ASR-2B Core ML bundle](https://huggingface.co/nl1cs/vi-asr-2b/tree/main/ane) for the Apple Neural Engine (ANE). It uses mixed precision, including 4-bit weights.

## Transcribe a file

In Swift Package Manager, add `https://github.com/ntna141/ViASR` on the `main` branch and link `ViASR`. The first transcription downloads [about 699 MB](https://huggingface.co/nl1cs/vi-asr-2b/tree/13717686b2e191c86da3ed1378c9aec3910bf46d/ane). Later requests work offline.

```swift
import ViASR

let transcript = try await Transcriber.transcribe(fileURL)
print(transcript.text)

for segment in transcript.segments {
    print(segment.range, segment.text)
}
```

ViASR mixes audio to mono and resamples it to 16 kHz. For long recordings, [Silero VAD](https://github.com/snakers4/silero-vad/releases/tag/v6.3) finds pauses between 30 and 35 seconds. Segment times refer to windows in the original recording. They do not mark individual words.

For mono `[Float]` samples, pass the source sample rate.

```swift
let transcript = try await Transcriber.transcribe(samples, sampleRate: 48_000)
```

## Dictation

Your app handles microphone access and capture. Send mono buffers at a fixed sample rate. Wait for each `append` to return.

```swift
let session = Transcriber.shared.dictation()
for try await samples in buffers {
    try await session.append(samples, sampleRate: 48_000)
}
let transcript = try await session.finish()
print(transcript.text)
```

By default, ViASR finalizes a phrase after six seconds of silence. Use `dictation(onPause: .milliseconds(700))` for faster results. Read `session.segments` in a separate task for final phrases. Call `finish()` to include the last phrase or `await session.cancel()` to discard pending audio.

### Live previews

Each interim result replaces the current preview. Keep final phrases and clear the preview after each one. Use one reader per stream.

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

## Mac command line

Run either command from the package directory.

```sh
swift run -c release viasr-dictate
swift run -c release viasr-dictate --mode interim
```

Allow microphone access. Wait for `Listening`, then speak. Press Return or Ctrl+C to finish.

The CLI saves a WAV file in `Recordings/` by default. Use `--no-save` to skip saving or `--output take.wav` to choose a new file. Replay with `--input take.wav`. Use `--pause-ms 500` to set the pause or `--model DIRECTORY` for a local bundle.

## Model loading

`.automatic` selects `.ane`, which lets Core ML use the ANE and CPU. Use `.cpu` to run the same bundle on the CPU alone.

```swift
let asr = Transcriber(inference: .ane)
try await asr.load()
let transcript = try await asr.transcribe(fileURL)
await asr.unload()
```

Loading is optional. ViASR releases the engine after 60 idle seconds and reloads it on demand. Set `idleUnload: nil` to disable the timer. The files stay on disk.

| Method | Use |
| --- | --- |
| `Transcriber.download()` | Download and verify the model in advance. |
| `Transcriber.isInstalled()` | Check the local installation. |
| `Transcriber.loadIfInstalled()` | Load offline or return `nil` if the installation is incomplete. |
| `Transcriber.load(from: aneDirectory)` | Verify and load a local bundle. |

See the [encoder experiment](Tools/Encoder/README.md), [decoder experiment](Tools/Decoder/README.md), and [Silero license](Sources/ViASR2B/Silero-LICENSE.txt).
