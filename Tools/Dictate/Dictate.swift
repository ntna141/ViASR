import AVFoundation
import Darwin
import ViASR

struct Failure: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

func status(_ text: String) {
    FileHandle.standardError.write(Data(text.utf8))
}

struct Options {
    static let help = """
    Usage: viasr-dictate [options]

      --mode finalOnly|interim   Print final phrases or also show live previews
      --pause-ms N               Pause before a phrase ends (default 6000)
      --output PATH.wav          Save mono audio here instead of Recordings/
      --no-save                  Disable recording
      --input FILE               Replay audio in real time without the microphone
      --model DIRECTORY          Load a local model instead of the default
      -h, --help                 Show this help

    Press Return or Ctrl+C to stop dictation and finish the last phrase.
    Microphone audio is saved by default. Replay only saves with --output.
    """

    var mode = DictationMode.finalOnly
    var pause: Duration?
    var model: URL?
    var input: URL?
    var output: URL?

    init(_ arguments: [String]) throws {
        var args = arguments.makeIterator()
        var save = true
        while let option = args.next() {
            func value() throws -> String {
                guard let value = args.next(), !value.isEmpty, !value.hasPrefix("--") else {
                    throw Failure("Missing value for \(option)")
                }
                return value
            }
            switch option {
            case "--mode":
                switch try value() {
                case "finalOnly", "final-only": mode = .finalOnly
                case "interim": mode = .interim
                default: throw Failure("Use --mode finalOnly or --mode interim")
                }
            case "--pause-ms":
                guard let ms = Int(try value()), (32...35000).contains(ms) else {
                    throw Failure("Use a pause from 32 to 35000 ms")
                }
                pause = .milliseconds(ms)
            case "--model": model = URL(fileURLWithPath: try value())
            case "--input": input = URL(fileURLWithPath: try value())
            case "--output": output = URL(fileURLWithPath: try value())
            case "--no-save": save = false
            default: throw Failure("Unknown option \(option). Use --help for options.")
            }
        }
        if let output {
            guard save else { throw Failure("Choose either --no-save or --output") }
            guard output.pathExtension.lowercased() == "wav" else { throw Failure("Use a .wav output file") }
            guard !FileManager.default.fileExists(atPath: output.path) else {
                throw Failure("File already exists at \(output.path)")
            }
        } else if save, input == nil {
            let stamp = Date.now.ISO8601Format().replacingOccurrences(of: ":", with: "-")
            let name = "\(stamp)-\(mode)-\(UUID().uuidString.prefix(6)).wav"
            output = URL(fileURLWithPath: "Recordings/\(name)")
        }
    }
}

@main
struct Dictate {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        if args.contains("--help") || args.contains("-h") {
            print(Options.help)
            return
        }
        do {
            try await run(Options(args))
        } catch {
            status("Error: \(error.localizedDescription)\n")
            exit(1)
        }
    }

    private static func run(_ options: Options) async throws {
        if options.input == nil, !(await AVCaptureDevice.requestAccess(for: .audio)) {
            throw Failure("Allow microphone access for your terminal in System Settings > Privacy & Security > Microphone.")
        }
        status("Loading model…\n")
        let asr: Transcriber
        if let model = options.model {
            asr = try await Transcriber.load(from: model)
        } else {
            asr = try await Transcriber.load()
        }
        let session = asr.dictation(mode: options.mode, onPause: options.pause)
        let display = Task { try await show(session) }
        do {
            if let input = options.input {
                try await replay(input, output: options.output, session: session)
            } else {
                try await record(output: options.output, session: session)
            }
            let result = try await session.finish()
            try await display.value
            if result.text.isEmpty { status("No speech recognized.\n") }
        } catch {
            await session.cancel()
            _ = await display.result
            throw error
        }
    }

    private static func show(_ session: DictationSession) async throws {
        let terminal = isatty(STDERR_FILENO) == 1
        var preview = false
        func clear() {
            if preview { status("\r\u{1B}[2K") }
            preview = false
        }
        defer { clear() }
        for try await event in session.events {
            clear()
            switch event {
            case .interim(let segment):
                guard !segment.text.isEmpty else { continue }
                if terminal {
                    var size = winsize()
                    _ = ioctl(STDERR_FILENO, TIOCGWINSZ, &size)
                    let columns = size.ws_col == 0 ? 80 : Int(size.ws_col)
                    status(String(segment.text.suffix(columns - 1)))
                    preview = true
                } else {
                    status("Interim: \(segment.text)\n")
                }
            case .final(let segment):
                FileHandle.standardOutput.write(Data((segment.text + "\n").utf8))
            }
        }
    }
}
